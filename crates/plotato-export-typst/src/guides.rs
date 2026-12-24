use super::helpers::{
    Mapper2D, TypstBbox, TypstLabel, annotation_typst_bbox, push_positioned,
    rotated_annotation_center,
};
use super::projections::taylor_geometry;
use plotato_core::{AxesProjection, AxesSpec, ColorNorm, ScaleKind, Side};
use plotato_geo::{GeoProjection, project_lonlat, project_lonlat_shifted};
use plotato_layout::{AxesLayout, ColorbarLayout, LegendLayout, Rect};
use plotato_style::{FontWeight, TextAlign, Theme, TickDirection, estimate_text_size};
use std::borrow::Cow;

pub(super) fn collect_axes_annotations<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
    bboxes: &mut std::collections::HashMap<usize, TypstBbox>,
) {
    collect_annotations_with_bounds(ax, al, al.x_bounds, al.y_bounds, theme, out, bboxes);
    if let (Some(tx), Some(tl)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        collect_annotations_with_bounds(tx, al, al.x_bounds, tl.bounds, theme, out, bboxes);
    }
    if let (Some(ty), Some(tl)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        collect_annotations_with_bounds(ty, al, tl.bounds, al.y_bounds, theme, out, bboxes);
    }
}

fn globe_disc_rect(plot_box: Rect) -> Rect {
    let size = plot_box.width.min(plot_box.height).max(0.0);
    let radius_pt = 0.44 * size;
    let cx = plot_box.center_x();
    let cy = plot_box.center_y();
    Rect::new(
        cx - radius_pt,
        cy - radius_pt,
        2.0 * radius_pt,
        2.0 * radius_pt,
    )
}

fn collect_annotations_with_bounds<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
    bboxes: &mut std::collections::HashMap<usize, TypstBbox>,
) {
    if ax.annotations.is_empty() {
        return;
    }
    let cart_mapper = Mapper2D {
        plot_box: al.plot_box,
        x_bounds,
        y_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };

    for ann in &ax.annotations {
        let pos = if ann.in_axes_fraction {
            Some((
                al.plot_box.x + ann.x * al.plot_box.width,
                al.plot_box.y + (1.0 - ann.y) * al.plot_box.height,
            ))
        } else {
            match &ax.projection {
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                    cart_mapper.map_point(ann.x, ann.y)
                }
                AxesProjection::ThreeD(_) => None,
                AxesProjection::Polar => {
                    let pb = al.plot_box;
                    let min_dim = pb.width.min(pb.height);
                    let label_margin = (min_dim * 0.14).clamp(12.0, 20.0);
                    let radius = (0.5 * min_dim - label_margin).max(8.0);
                    let (r_min, r_max) = al.y_bounds;
                    let polar = &ax.config.polar;
                    let r_origin = polar
                        .r0
                        .filter(|v| v.is_finite())
                        .map(|r0| if r0 < r_min { r0 } else { r_min })
                        .unwrap_or(r_min);
                    let r_scale_log =
                        polar.r_scale_log || matches!(ax.config.yscale, ScaleKind::Log { .. });
                    let theta0_rad = if polar.theta0_deg.is_finite() {
                        polar.theta0_deg.to_radians()
                    } else {
                        0.0
                    };
                    let theta_dir = if polar.theta_dir.is_finite() && polar.theta_dir < 0.0 {
                        -1.0
                    } else {
                        1.0
                    };
                    let pr_opt = if !ann.x.is_finite() || !ann.y.is_finite() {
                        None
                    } else if r_scale_log {
                        let lo = if r_origin > 0.0 {
                            r_origin
                        } else if r_min > 0.0 {
                            r_min
                        } else {
                            (r_max * 1e-3).min(1.0).max(1e-12)
                        };
                        if ann.y > 0.0 && r_max > lo {
                            let ls = r_max.log10() - lo.log10();
                            (ls.abs() >= 1e-30)
                                .then(|| ((ann.y.log10() - lo.log10()) / ls).max(0.0) * radius)
                        } else {
                            None
                        }
                    } else {
                        let span = r_max - r_origin;
                        (span.is_finite() && span.abs() >= 1e-30)
                            .then(|| ((ann.y - r_origin) / span).max(0.0) * radius)
                    };
                    pr_opt.and_then(|pr| {
                        let ang = theta0_rad + theta_dir * ann.x;
                        let px = pb.center_x() + pr * ang.cos();
                        let py = pb.center_y() - pr * ang.sin();
                        (px.is_finite() && py.is_finite()).then_some((px, py))
                    })
                }
                AxesProjection::Geo {
                    projection,
                    center_lon,
                    ..
                } => project_lonlat_shifted(ann.x, ann.y, *projection, *center_lon).and_then(|p| {
                    let gm = Mapper2D {
                        plot_box: al.plot_box,
                        x_bounds: al.x_bounds,
                        y_bounds: al.y_bounds,
                        xscale: &ScaleKind::Linear,
                        yscale: &ScaleKind::Linear,
                        invert_x: ax.config.invert_x,
                        invert_y: ax.config.invert_y,
                    };
                    gm.map_point(p[0], p[1])
                }),
                AxesProjection::Globe3D { camera, .. } => {
                    let proj = GeoProjection::Orthographic {
                        center_lon: camera.azim_deg,
                        center_lat: camera.elev_deg,
                    };
                    project_lonlat(ann.x, ann.y, proj).and_then(|p| {
                        let gm = Mapper2D {
                            plot_box: globe_disc_rect(al.plot_box),
                            x_bounds: (-1.0, 1.0),
                            y_bounds: (-1.0, 1.0),
                            xscale: &ScaleKind::Linear,
                            yscale: &ScaleKind::Linear,
                            invert_x: false,
                            invert_y: false,
                        };
                        gm.map_point(p[0], p[1])
                    })
                }
                AxesProjection::Taylor {
                    quadrant, std_max, ..
                } => {
                    let g = taylor_geometry(al.plot_box, al.y_bounds.1, *quadrant, *std_max, theme);
                    let tm = Mapper2D {
                        plot_box: g.taylor_box,
                        x_bounds: g.x_bounds,
                        y_bounds: g.y_bounds,
                        xscale: &ScaleKind::Linear,
                        yscale: &ScaleKind::Linear,
                        invert_x: false,
                        invert_y: false,
                    };
                    tm.map_point(ann.x, ann.y)
                }
            }
        };
        if let Some((px, py)) = pos {
            let fs = ann.font_size.unwrap_or(theme.font_size);
            let n_lines = ann.text.split('\n').count().max(1);
            let ls = ann
                .linespacing
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(plotato_style::DEFAULT_LINESPACING);
            let cy =
                plotato_style::valign_center_y_with_linespacing(py, ann.valign, fs, n_lines, ls);
            let rot = if ann.rotation_deg.is_finite() {
                ann.rotation_deg
            } else {
                0.0
            };
            let (lx, ly) = rotated_annotation_center(px, py, cy, rot);
            if let Some(bb) = annotation_typst_bbox(ann, theme) {
                bboxes.insert(out.len(), bb);
            }
            out.push(TypstLabel {
                text: Cow::Borrowed(&ann.text),
                x: lx,
                y: ly,
                font_size: fs,
                weight: ann.font_weight,
                italic: ann.italic,
                color: ann.color.unwrap_or(theme.label_color),
                align: ann.align,
                rotation_deg: rot,
                is_auto_tick: false,
            });
        }
    }
}

fn typst_clean_sorted_boundaries(boundaries: &[f64]) -> Option<Vec<f64>> {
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

fn typst_colorbar_value_to_frac(v: f64, vmin: f64, vmax: f64, norm: &ColorNorm) -> Option<f64> {
    if !v.is_finite() {
        return None;
    }
    match norm {
        ColorNorm::Boundary(edges) | ColorNorm::Segmented(edges) => {
            if let Some(clean) = typst_clean_sorted_boundaries(edges) {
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
            if let Some(clean) = typst_clean_sorted_boundaries(boundaries) {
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
            return typst_colorbar_value_to_frac(v, vmin, vmax, inner);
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

pub(super) fn collect_colorbar_labels<'a>(
    cb: &'a ColorbarLayout,
    theme: &Theme,
    ticks_are_auto: bool,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let r = cb.bar_rect;
    let has_min = matches!(
        cb.extend,
        plotato_core::ColorbarExtend::Min | plotato_core::ColorbarExtend::Both
    );
    let has_max = matches!(
        cb.extend,
        plotato_core::ColorbarExtend::Max | plotato_core::ColorbarExtend::Both
    );
    let (thickness, length) = if cb.horizontal {
        (r.height, r.width)
    } else {
        (r.width, r.height)
    };
    let cap_len = if has_min || has_max {
        if let Some(custom_cap) = cb.extend_size_pt.filter(|v| v.is_finite() && *v > 0.0) {
            custom_cap.min(length * 0.35)
        } else {
            (thickness * 0.7).min(length * 0.14).max(0.0)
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

    let raw_tick_len = cb
        .tick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let tick_len = match cb.tick_dir.unwrap_or(TickDirection::Out) {
        TickDirection::In => 0.0,
        TickDirection::Out | TickDirection::InOut => raw_tick_len,
    };
    let tick_pad = theme.tick_major_pad;
    let tick_col = theme.tick_color;
    let tick_fs = cb
        .tick_label_size
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_side = match (cb.horizontal, cb.tick_loc) {
        (true, Some(s @ (Side::Top | Side::Bottom))) => s,
        (false, Some(s @ (Side::Left | Side::Right))) => s,
        _ => cb.side,
    };

    for t in &cb.ticks.major {
        if !t.value.is_finite() || t.label.is_empty() {
            continue;
        }
        let Some(u) = typst_colorbar_value_to_frac(t.value, cb.vmin, cb.vmax, &cb.norm) else {
            continue;
        };
        let (_, th) = estimate_text_size(&t.label, tick_fs, false);
        let (x, y, align) = match tick_side {
            Side::Right => (
                body.right() + tick_len + tick_pad,
                body.bottom() - u * body.height,
                TextAlign::Left,
            ),
            Side::Left => (
                body.x - tick_len - tick_pad,
                body.bottom() - u * body.height,
                TextAlign::Right,
            ),
            Side::Bottom => (
                body.x + u * body.width,
                body.bottom() + tick_len + tick_pad + 0.5 * th,
                TextAlign::Center,
            ),
            Side::Top => (
                body.x + u * body.width,
                body.y - tick_len - tick_pad - 0.5 * th,
                TextAlign::Center,
            ),
        };
        out.push(TypstLabel {
            text: Cow::Borrowed(&t.label),
            x,
            y,
            font_size: tick_fs,
            weight: FontWeight::Normal,
            color: tick_col,
            align,
            rotation_deg: 0.0,
            italic: false,
            is_auto_tick: ticks_are_auto,
        });
    }

    if let Some(label) = &cb.label {
        push_positioned(out, label);
    }
}

pub(super) fn collect_legend_labels<'a>(
    legend: &'a LegendLayout,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    if legend.items.is_empty() && legend.title.is_none() {
        return;
    }
    if let Some(title) = &legend.title {
        push_positioned(out, title);
    }
    for item in &legend.items {
        if item.entry.label.is_empty() {
            continue;
        }
        out.push(TypstLabel {
            text: Cow::Borrowed(&item.entry.label),
            x: item.label_x,
            y: item.label_y,
            font_size: legend.fontsize,
            weight: FontWeight::Normal,
            color: legend.item_text_color(item, theme),
            align: TextAlign::Left,
            rotation_deg: 0.0,
            italic: false,
            is_auto_tick: false,
        });
    }
}
