//! Deterministic curved-boundary geographic graticule edge label layout and collision avoidance.

use crate::{GeoEdgeLabelLayout, Rect, active_layout_text_mode, measure_text_for_mode};
use plotato_core::{AxesProjection, AxesSpec};
use plotato_geo::{
    GeoLabelSides, geo_tick_labels_with_options, resolve_effective_lat_sides,
    resolve_effective_lon_sides, resolve_geo_graticule_step,
};
use plotato_style::{TextAlign, Theme};

const COLLISION_GAP_X_PT: f64 = 2.5;
const COLLISION_GAP_Y_PT: f64 = 2.0;
const TICK_MARK_LEN_PT: f64 = 2.5;

#[inline]
fn normalize_2d(v: [f64; 2], fallback: [f64; 2]) -> [f64; 2] {
    let len = v[0].hypot(v[1]);
    if len.is_finite() && len > 1e-12 {
        [v[0] / len, v[1] / len]
    } else {
        fallback
    }
}

#[inline]
fn orient_canvas_tangent(t: [f64; 2]) -> ([f64; 2], f64) {
    let [mut tx, mut ty] = normalize_2d(t, [1.0, 0.0]);
    if tx < -1e-9 || (tx.abs() <= 1e-9 && ty < 0.0) {
        tx = -tx;
        ty = -ty;
    }
    let mut deg = ty.atan2(tx).to_degrees();
    if deg > 90.0 {
        deg -= 180.0;
    } else if deg <= -90.0 {
        deg += 180.0;
    }
    if deg.abs() < 0.25 {
        deg = 0.0;
    }
    ([tx, ty], deg)
}

#[inline]
fn boxes_overlap(a: [f64; 4], b: [f64; 4], gap_x: f64, gap_y: f64) -> bool {
    a[0] < b[2] + gap_x && a[2] + gap_x > b[0] && a[1] < b[3] + gap_y && a[3] + gap_y > b[1]
}

#[inline]
fn effective_geo_font_size(ax: &AxesSpec, theme: &Theme, is_lon: bool) -> f64 {
    let override_sz = if is_lon {
        ax.config.tick_label_size_x
    } else {
        ax.config.tick_label_size_y
    };
    override_sz
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or_else(|| (theme.tick_label_size * 0.92).max(6.5))
}

/// Estimates per-side `(left, right, top, bottom)` margin reservations in `pt` for Geo edge labels.
pub(crate) fn estimate_geo_label_padding(ax: &AxesSpec, theme: &Theme) -> (f64, f64, f64, f64) {
    let AxesProjection::Geo {
        projection,
        lonlim,
        latlim,
        show_labels,
        show_lon_labels,
        show_lat_labels,
        lon_label_sides,
        lat_label_sides,
        dms,
        round_boundary,
        rotate_labels,
        ..
    } = &ax.projection
    else {
        return (0.0, 0.0, 0.0, 0.0);
    };

    let lon_sides = resolve_effective_lon_sides(
        *projection,
        *lonlim,
        *latlim,
        *round_boundary,
        *show_labels,
        *show_lon_labels,
        *lon_label_sides,
    );
    let lat_sides = resolve_effective_lat_sides(*show_labels, *show_lat_labels, *lat_label_sides);
    let active = lon_sides.union(lat_sides);
    if active.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }

    let mode = active_layout_text_mode();
    let family = theme
        .font_families
        .first()
        .map(String::as_str)
        .unwrap_or("");
    let fs_lon = effective_geo_font_size(ax, theme, true);
    let fs_lat = effective_geo_font_size(ax, theme, false);

    let sample_lon = if *dms { "120°30'W" } else { "120°W" };
    let sample_lat = if *dms { "60°30'N" } else { "60°N" };
    let (lon_w, lon_h) = measure_text_for_mode(sample_lon, fs_lon, false, family, mode);
    let (lat_w, lat_h) = measure_text_for_mode(sample_lat, fs_lat, false, family, mode);
    let max_w = lon_w.max(lat_w);
    let max_h = lon_h.max(lat_h);
    let pad = theme.tick_major_pad.max(3.0) + TICK_MARK_LEN_PT + 2.0;

    let horiz_extent = if *rotate_labels {
        (pad + (0.65 * max_w).max(max_h) + 4.0).max(22.0)
    } else {
        (pad + max_w + 3.0).max(22.0)
    };
    let vert_extent = if *rotate_labels {
        (pad + (0.45 * max_w).max(max_h) + 3.0).max(14.0)
    } else {
        (pad + max_h + 3.0).max(14.0)
    };

    // Preserve symmetric gutter when using boolean `show_labels` / `show_lon_labels` /
    // `show_lat_labels` without explicit side strings, and exact per-side gutter when explicit
    // `lon_label_sides` / `lat_label_sides` are supplied.
    let sym_lat = lat_label_sides.is_none() && show_lat_labels.unwrap_or(*show_labels);
    let sym_lon = lon_label_sides.is_none() && show_lon_labels.unwrap_or(*show_labels);

    let left = if active.left || sym_lat {
        horiz_extent
    } else {
        0.0
    };
    let right = if active.right || sym_lat {
        horiz_extent
    } else {
        0.0
    };
    let top = if active.top || sym_lon {
        vert_extent
    } else {
        0.0
    };
    let bottom = if active.bottom || sym_lon {
        vert_extent
    } else {
        0.0
    };
    (left, right, top, bottom)
}

struct CandidateLabel {
    text: String,
    anchor_x: f64,
    anchor_y: f64,
    cx: f64,
    cy: f64,
    cn: [f64; 2],
    ct: [f64; 2],
    tw: f64,
    half_w: f64,
    half_h: f64,
    font_size: f64,
    color: plotato_style::Color,
    align: TextAlign,
    rotation_deg: f64,
    is_lon: bool,
    side: u8,
    value_deg: f64,
    priority: u8,
    draw_tick_mark: bool,
    is_inline_equator: bool,
}

impl CandidateLabel {
    #[inline]
    fn bbox_at(&self, cx: f64, cy: f64) -> [f64; 4] {
        [
            cx - self.half_w,
            cy - self.half_h,
            cx + self.half_w,
            cy + self.half_h,
        ]
    }

    #[inline]
    fn text_anchor_from_center(&self, cx: f64, cy: f64) -> (f64, f64) {
        if self.rotation_deg.abs() > 1e-6 {
            (cx, cy)
        } else {
            match self.align {
                TextAlign::Left => (cx - 0.5 * self.tw, cy),
                TextAlign::Right => (cx + 0.5 * self.tw, cy),
                TextAlign::Center => (cx, cy),
            }
        }
    }
}

/// Solves exact boundary-intersection positions, outward offsets, optional tangent-aligned
/// rotations, and pole-safe collision-free placement for all Geo graticule edge labels on `ax`.
pub fn solve_geo_edge_labels(
    ax: &AxesSpec,
    plot_box: Rect,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    theme: &Theme,
) -> Vec<GeoEdgeLabelLayout> {
    let AxesProjection::Geo {
        projection,
        center_lon,
        lonlim,
        latlim,
        boundinglat,
        lon_step,
        lat_step,
        show_labels,
        show_lon_labels,
        show_lat_labels,
        lon_label_sides,
        lat_label_sides,
        dms,
        round_boundary,
        rotate_labels,
        lon_lines,
        lat_lines,
        ..
    } = &ax.projection
    else {
        return Vec::new();
    };

    let lon_sides = resolve_effective_lon_sides(
        *projection,
        *lonlim,
        *latlim,
        *round_boundary,
        *show_labels,
        *show_lon_labels,
        *lon_label_sides,
    );
    let lat_sides = resolve_effective_lat_sides(*show_labels, *show_lat_labels, *lat_label_sides);
    if lon_sides.is_empty() && lat_sides.is_empty() {
        return Vec::new();
    }

    let dx = x_bounds.1 - x_bounds.0;
    let dy = y_bounds.1 - y_bounds.0;
    if !dx.is_finite()
        || !dy.is_finite()
        || dx.abs() < 1e-12
        || dy.abs() < 1e-12
        || plot_box.width <= 1.0
        || plot_box.height <= 1.0
    {
        return Vec::new();
    }

    let sx = if ax.config.invert_x {
        -plot_box.width / dx
    } else {
        plot_box.width / dx
    };
    let sy = if ax.config.invert_y {
        plot_box.height / dy
    } else {
        -plot_box.height / dy
    };

    let map_point = |mx: f64, my: f64| -> Option<(f64, f64)> {
        if !mx.is_finite() || !my.is_finite() {
            return None;
        }
        let tx = (mx - x_bounds.0) / dx;
        let ty = (my - y_bounds.0) / dy;
        let px = if ax.config.invert_x {
            plot_box.right() - tx * plot_box.width
        } else {
            plot_box.x + tx * plot_box.width
        };
        let py = if ax.config.invert_y {
            plot_box.y + ty * plot_box.height
        } else {
            plot_box.bottom() - ty * plot_box.height
        };
        (px.is_finite() && py.is_finite()).then_some((px, py))
    };

    let lon_span = lonlim
        .map(|(a, b)| (b - a).abs())
        .filter(|s| s.is_finite() && *s > 0.0);
    let lat_span = latlim
        .map(|(a, b)| (b - a).abs())
        .filter(|s| s.is_finite() && *s > 0.0)
        .or_else(|| {
            boundinglat
                .filter(|b| b.is_finite())
                .map(|b| (90.0 - b.abs()).clamp(1.0, 90.0))
        });

    let eff_lon_step = resolve_geo_graticule_step(*lon_step, lon_span, *projection);
    let eff_lat_step = resolve_geo_graticule_step(*lat_step, lat_span, *projection);

    let ticks = geo_tick_labels_with_options(
        *projection,
        *center_lon,
        eff_lon_step,
        eff_lat_step,
        lon_lines.as_deref(),
        lat_lines.as_deref(),
        *lonlim,
        *latlim,
        *boundinglat,
        *round_boundary,
        *dms,
    );

    let mode = active_layout_text_mode();
    let family = theme
        .font_families
        .first()
        .map(String::as_str)
        .unwrap_or("");
    let is_polar_rim =
        projection.is_polar() && lonlim.is_none() && latlim.is_none() && *round_boundary;
    let base_pad = theme.tick_major_pad.max(3.0)
        + if is_polar_rim {
            2.0
        } else {
            TICK_MARK_LEN_PT + 1.0
        };

    let mut candidates: Vec<CandidateLabel> = Vec::with_capacity(ticks.len());

    for tick in ticks {
        if tick.label.is_empty() {
            continue;
        }
        let sides: GeoLabelSides = if tick.is_lon { lon_sides } else { lat_sides };
        if !sides.contains_side(tick.side) {
            continue;
        }
        // When both bottom and top lon labels are enabled on a pole-collapsed global map
        // (e.g. Mollweide), keep only the below-equator inline label to avoid duplicates.
        if tick.is_inline_equator && tick.side == 1 && sides.bottom {
            continue;
        }

        let Some((bx, by)) = map_point(tick.x, tick.y) else {
            continue;
        };

        // Transform boundary tangent & outward normal covariantly into canvas space (+y down)
        let fallback_cn = match tick.side {
            0 => [0.0, 1.0],
            1 => [0.0, -1.0],
            2 => [-1.0, 0.0],
            _ => [1.0, 0.0],
        };
        let cn = normalize_2d([tick.normal[0] / sx, tick.normal[1] / sy], fallback_cn);
        let (ct, tangent_deg) = orient_canvas_tangent([tick.tangent[0] * sx, tick.tangent[1] * sy]);

        let fs = effective_geo_font_size(ax, theme, tick.is_lon);
        let (tw, th) = measure_text_for_mode(&tick.label, fs, false, family, mode);
        let tick_col = if tick.is_lon {
            ax.config
                .x_color
                .or(ax.config.y_color)
                .unwrap_or(theme.tick_color)
        } else {
            ax.config
                .y_color
                .or(ax.config.x_color)
                .unwrap_or(theme.tick_color)
        };

        let (cx, cy, align, rotation_deg, half_w, half_h, draw_tick_mark) =
            if tick.is_inline_equator {
                let dir = if cn[1] >= 0.0 { 1.0 } else { -1.0 };
                (
                    bx,
                    by + dir * (0.5 * th + 2.5),
                    TextAlign::Center,
                    0.0,
                    0.5 * tw,
                    0.5 * th,
                    false,
                )
            } else if *rotate_labels {
                let rot = tangent_deg;
                let (sin_r, cos_r) = rot.to_radians().sin_cos();
                let hw = 0.5 * (tw * cos_r.abs() + th * sin_r.abs());
                let hh = 0.5 * (tw * sin_r.abs() + th * cos_r.abs());
                let dist = base_pad + 0.5 * th;
                (
                    bx + cn[0] * dist,
                    by + cn[1] * dist,
                    TextAlign::Center,
                    rot,
                    hw,
                    hh,
                    !is_polar_rim,
                )
            } else {
                let hw = 0.5 * tw;
                let hh = 0.5 * th;
                if cn[0] < -0.95 {
                    let x_edge = bx - base_pad;
                    (
                        x_edge - hw,
                        by + cn[1] * (base_pad + hh),
                        TextAlign::Right,
                        0.0,
                        hw,
                        hh,
                        !is_polar_rim,
                    )
                } else if cn[0] > 0.95 {
                    let x_edge = bx + base_pad;
                    (
                        x_edge + hw,
                        by + cn[1] * (base_pad + hh),
                        TextAlign::Left,
                        0.0,
                        hw,
                        hh,
                        !is_polar_rim,
                    )
                } else {
                    // Exact support function of horizontal box along outward normal: guarantees
                    // every corner of the label box clears the curved boundary tangent by `base_pad`.
                    let d_support = 0.5 * (tw * cn[0].abs() + th * cn[1].abs());
                    let dist = base_pad + d_support;
                    (
                        bx + cn[0] * dist,
                        by + cn[1] * dist,
                        TextAlign::Center,
                        0.0,
                        hw,
                        hh,
                        !is_polar_rim,
                    )
                }
            };

        // Deduplicate near-coincident identical labels (e.g. wrapped +/-180 deg seams)
        let dup = candidates.iter().any(|prev| {
            prev.is_lon == tick.is_lon
                && prev.text == tick.label
                && (prev.anchor_x - bx).hypot(prev.anchor_y - by) < 4.0
        });
        if dup {
            continue;
        }

        candidates.push(CandidateLabel {
            text: tick.label,
            anchor_x: bx,
            anchor_y: by,
            cx,
            cy,
            cn,
            ct,
            tw,
            half_w,
            half_h,
            font_size: fs,
            color: tick_col,
            align,
            rotation_deg,
            is_lon: tick.is_lon,
            side: tick.side,
            value_deg: tick.value_deg,
            priority: tick.priority,
            draw_tick_mark,
            is_inline_equator: tick.is_inline_equator,
        });
    }

    // Priority-ordered greedy placement with bounded tangential force-nudge:
    // Cardinals (0°, ±90°, 180°) are placed first so they are never thinned near converging poles.
    candidates.sort_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then_with(|| a.value_deg.abs().total_cmp(&b.value_deg.abs()))
            .then_with(|| a.side.cmp(&b.side))
            .then_with(|| a.is_lon.cmp(&b.is_lon))
            .then_with(|| a.value_deg.total_cmp(&b.value_deg))
    });

    let mut placed_bboxes: Vec<[f64; 4]> = Vec::with_capacity(candidates.len());
    let mut placed: Vec<GeoEdgeLabelLayout> = Vec::with_capacity(candidates.len());

    const NUDGE_OFFSETS_PT: [f64; 7] = [0.0, 2.0, -2.0, 4.0, -4.0, 6.0, -6.0];

    for cand in candidates {
        let mut chosen: Option<(f64, f64, [f64; 4])> = None;
        for &nudge in &NUDGE_OFFSETS_PT {
            if cand.is_inline_equator && nudge.abs() > 4.0 {
                continue;
            }
            // Add small outward bias on tangential nudges so concave curved arcs (e.g. conic top)
            // never allow a nudged box to intrude across the frame boundary.
            let outward_bias = if nudge.abs() > 0.0 && !cand.is_inline_equator {
                0.25 * nudge.abs()
            } else {
                0.0
            };
            let try_cx = cand.cx + cand.ct[0] * nudge + cand.cn[0] * outward_bias;
            let try_cy = cand.cy + cand.ct[1] * nudge + cand.cn[1] * outward_bias;
            let try_bbox = cand.bbox_at(try_cx, try_cy);
            let collides = placed_bboxes
                .iter()
                .any(|&pb| boxes_overlap(try_bbox, pb, COLLISION_GAP_X_PT, COLLISION_GAP_Y_PT));
            if !collides {
                chosen = Some((try_cx, try_cy, try_bbox));
                break;
            }
        }

        if let Some((final_cx, final_cy, final_bbox)) = chosen {
            let (lx, ly) = cand.text_anchor_from_center(final_cx, final_cy);
            placed_bboxes.push(final_bbox);
            placed.push(GeoEdgeLabelLayout {
                text: cand.text,
                x: lx,
                y: ly,
                anchor_x: cand.anchor_x,
                anchor_y: cand.anchor_y,
                normal: cand.cn,
                font_size: cand.font_size,
                color: cand.color,
                align: cand.align,
                rotation_deg: cand.rotation_deg,
                is_lon: cand.is_lon,
                side: cand.side,
                value_deg: cand.value_deg,
                draw_tick_mark: cand.draw_tick_mark,
                bbox: final_bbox,
            });
        }
    }

    // Deterministic output order for reproducible SVG/PDF/JSON snapshots
    placed.sort_by(|a, b| {
        a.is_lon
            .cmp(&b.is_lon)
            .then_with(|| a.side.cmp(&b.side))
            .then_with(|| a.value_deg.total_cmp(&b.value_deg))
    });

    placed
}

/// Checks that no two placed geographic edge labels have overlapping bounding boxes.
pub fn geo_labels_have_zero_overlap(labels: &[GeoEdgeLabelLayout]) -> bool {
    for i in 0..labels.len() {
        for j in (i + 1)..labels.len() {
            if boxes_overlap(labels[i].bbox, labels[j].bbox, 0.0, 0.0) {
                return false;
            }
        }
    }
    true
}
