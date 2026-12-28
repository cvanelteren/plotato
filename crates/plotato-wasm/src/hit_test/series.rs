use super::linear::{LinearQuery, hit_test_line_linear, hit_test_scatter_linear};
use super::resolve::{
    FastScreenMapper, ResolvedAxis, dist_point_to_rect_sq, dist_point_to_segment,
    dist_point_to_segment_sq, project_mark_xy, try_update_best,
};
use super::{MarkHit, series_kind_name};
use plotato_core::{AxesProjection, ScaleKind, SeriesSpec, compute_histogram};

pub(super) struct LocalHit {
    pub(super) point_index: usize,
    pub(super) data_x: f64,
    pub(super) data_y: f64,
    pub(super) screen_x: f64,
    pub(super) screen_y: f64,
    pub(super) dist_sq: f64,
    pub(super) value: Option<f64>,
}

#[inline]
fn initial_best_limit(best: &Option<MarkHit>, radius_px: f64) -> (f64, f64, bool) {
    match best.as_ref() {
        Some(b) if b.distance_px <= radius_px => {
            (b.distance_px, b.distance_px * b.distance_px, true)
        }
        _ => (radius_px, radius_px * radius_px, false),
    }
}

#[inline]
fn commit_local_hit(
    best: &mut Option<MarkHit>,
    local: Option<LocalHit>,
    axes_id: usize,
    series_index: usize,
    series: &SeriesSpec,
    radius_px: f64,
) {
    if let Some(h) = local {
        let dist = h.dist_sq.sqrt();
        if dist.is_finite()
            && dist <= radius_px
            && best.as_ref().is_none_or(|b| dist < b.distance_px)
        {
            *best = Some(MarkHit {
                axes_id,
                series_index,
                series_label: series.label().map(str::to_string),
                series_kind: series_kind_name(series).to_string(),
                point_index: h.point_index,
                data_x: h.data_x,
                data_y: h.data_y,
                screen_x: h.screen_x,
                screen_y: h.screen_y,
                distance_px: dist,
                value: h.value,
            });
        }
    }
}

pub(super) fn hit_test_series_on_axis(
    axis: &ResolvedAxis<'_>,
    series_index: usize,
    series: &SeriesSpec,
    px: f64,
    py: f64,
    radius_px: f64,
    best: &mut Option<MarkHit>,
) {
    let mapper = FastScreenMapper::from_resolved(axis);
    let is_geo = matches!(axis.ax.projection, AxesProjection::Geo { .. });
    let (mut best_r, mut best_d2, mut strict) = initial_best_limit(best, radius_px);
    let mut local: Option<LocalHit> = None;

    match series {
        SeriesSpec::Scatter {
            x,
            y,
            c_values,
            source_indices,
            ..
        } => {
            let n = x.len().min(y.len());
            if !is_geo
                && let Some((ox, kx, oy, ky)) = mapper.linear_coeffs()
                && kx != 0.0
                && ky != 0.0
            {
                let mut q = LinearQuery {
                    ox,
                    kx,
                    oy,
                    ky,
                    px,
                    py,
                    best_r,
                    best_d2,
                    strict,
                };
                let hit = hit_test_scatter_linear(
                    &mut q,
                    x,
                    y,
                    c_values.as_deref(),
                    source_indices.as_deref(),
                );
                commit_local_hit(best, hit, axis.ax.id, series_index, series, radius_px);
                return;
            }
            let fast_cart = mapper.is_cartesian() && !is_geo;
            for i in 0..n {
                let xi = x[i];
                let yi = y[i];
                if !xi.is_finite() || !yi.is_finite() {
                    continue;
                }
                let (sx, sy) = if fast_cart {
                    let Some(sx) = mapper.map_x_fast(xi) else {
                        continue;
                    };
                    let dx = sx - px;
                    if dx * dx > best_d2 {
                        continue;
                    }
                    let Some(sy) = mapper.map_y_fast(yi) else {
                        continue;
                    };
                    (sx, sy)
                } else {
                    let Some((mx, my)) = project_mark_xy(axis.ax, xi, yi) else {
                        continue;
                    };
                    let Some(pt) = mapper.map_xy(mx, my) else {
                        continue;
                    };
                    pt
                };
                let dx = sx - px;
                let dy = sy - py;
                let d2 = dx * dx + dy * dy;
                if d2.is_finite() && (if strict { d2 < best_d2 } else { d2 <= best_d2 }) {
                    best_d2 = d2;
                    strict = true;
                    let pt_idx = source_indices
                        .as_ref()
                        .and_then(|v| v.get(i).copied())
                        .unwrap_or(i);
                    let val = c_values
                        .as_ref()
                        .and_then(|cv| cv.get(i).copied())
                        .filter(|v| v.is_finite())
                        .or(Some(yi));
                    local = Some(LocalHit {
                        point_index: pt_idx,
                        data_x: xi,
                        data_y: yi,
                        screen_x: sx,
                        screen_y: sy,
                        dist_sq: d2,
                        value: val,
                    });
                }
            }
            commit_local_hit(best, local, axis.ax.id, series_index, series, radius_px);
        }
        SeriesSpec::Line { x, y, .. } => {
            let n = x.len().min(y.len());
            if !is_geo
                && let Some((ox, kx, oy, ky)) = mapper.linear_coeffs()
                && kx != 0.0
                && ky != 0.0
            {
                let mut q = LinearQuery {
                    ox,
                    kx,
                    oy,
                    ky,
                    px,
                    py,
                    best_r,
                    best_d2,
                    strict,
                };
                let hit = hit_test_line_linear(&mut q, x, y);
                commit_local_hit(best, hit, axis.ax.id, series_index, series, radius_px);
                return;
            }
            let fast_cart = mapper.is_cartesian() && !is_geo;
            let mut prev: Option<(usize, f64, f64, f64, f64)> = None;
            for i in 0..n {
                let xi = x[i];
                let yi = y[i];
                if !xi.is_finite() || !yi.is_finite() {
                    prev = None;
                    continue;
                }
                let (sx, sy) = if fast_cart {
                    let Some(sx) = mapper.map_x_fast(xi) else {
                        prev = None;
                        continue;
                    };
                    // If both previous and current X are strictly outside [px - best_r, px + best_r]
                    // on the same side, skip Y transform, vertex test, and segment test!
                    if let Some((_, _, _, psx, _)) = prev
                        && ((sx < px - best_r && psx < px - best_r)
                            || (sx > px + best_r && psx > px + best_r))
                    {
                        prev = Some((i, xi, yi, sx, f64::NAN));
                        continue;
                    }
                    let Some(sy) = mapper.map_y_fast(yi) else {
                        prev = None;
                        continue;
                    };
                    (sx, sy)
                } else {
                    let Some((mx, my)) = project_mark_xy(axis.ax, xi, yi) else {
                        prev = None;
                        continue;
                    };
                    let Some(pt) = mapper.map_xy(mx, my) else {
                        prev = None;
                        continue;
                    };
                    pt
                };
                let dx = sx - px;
                let dy = sy - py;
                let vd2 = dx * dx + dy * dy;
                if vd2.is_finite()
                    && (if strict {
                        vd2 < best_d2
                    } else {
                        vd2 <= best_d2
                    })
                {
                    best_d2 = vd2;
                    best_r = vd2.sqrt();
                    strict = true;
                    local = Some(LocalHit {
                        point_index: i,
                        data_x: xi,
                        data_y: yi,
                        screen_x: sx,
                        screen_y: sy,
                        dist_sq: vd2,
                        value: Some(yi),
                    });
                }
                if let Some((pi, px0, py0, psx, mut psy)) = prev {
                    if psy.is_nan()
                        && fast_cart
                        && let Some(mapped_py) = mapper.map_y_fast(py0)
                    {
                        psy = mapped_py;
                    }
                    if psy.is_finite() {
                        let min_x = psx.min(sx);
                        let max_x = psx.max(sx);
                        let min_y = psy.min(sy);
                        let max_y = psy.max(sy);
                        if px >= min_x - best_r
                            && px <= max_x + best_r
                            && py >= min_y - best_r
                            && py <= max_y + best_r
                        {
                            let (seg_d2, seg_t) =
                                dist_point_to_segment_sq(px, py, psx, psy, sx, sy);
                            if seg_d2.is_finite()
                                && (if strict {
                                    seg_d2 < best_d2
                                } else {
                                    seg_d2 <= best_d2
                                })
                            {
                                best_d2 = seg_d2;
                                best_r = seg_d2.sqrt();
                                strict = true;
                                let (use_idx, use_dx, use_dy, use_sx, use_sy) = if seg_t < 0.5 {
                                    (pi, px0, py0, psx, psy)
                                } else {
                                    (i, xi, yi, sx, sy)
                                };
                                local = Some(LocalHit {
                                    point_index: use_idx,
                                    data_x: use_dx,
                                    data_y: use_dy,
                                    screen_x: use_sx,
                                    screen_y: use_sy,
                                    dist_sq: seg_d2,
                                    value: Some(use_dy),
                                });
                            }
                        }
                    }
                }
                prev = Some((i, xi, yi, sx, sy));
            }
            commit_local_hit(best, local, axis.ax.id, series_index, series, radius_px);
        }
        SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            width,
            horizontal,
            ..
        } => {
            let n = positions.len().min(heights.len());
            let half_w = 0.5 * width.abs();
            for i in 0..n {
                let p = positions[i];
                let h = heights[i];
                let b = bottoms
                    .as_ref()
                    .and_then(|bs| bs.get(i).copied())
                    .unwrap_or(0.0);
                let top = b + h;
                if !p.is_finite() || !h.is_finite() || !b.is_finite() || !top.is_finite() {
                    continue;
                }
                let (sx0, sy0, sx1, sy1, tip_x, tip_y, data_x, data_y) = if *horizontal {
                    let Some((sx0, sy0)) = mapper.map_xy(b, p - half_w) else {
                        continue;
                    };
                    let Some((sx1, sy1)) = mapper.map_xy(top, p + half_w) else {
                        continue;
                    };
                    (sx0, sy0, sx1, sy1, top, p, top, p)
                } else {
                    let Some((sx0, sy0)) = mapper.map_xy(p - half_w, b) else {
                        continue;
                    };
                    let Some((sx1, sy1)) = mapper.map_xy(p + half_w, top) else {
                        continue;
                    };
                    (sx0, sy0, sx1, sy1, p, top, p, top)
                };
                let d2 = dist_point_to_rect_sq(px, py, sx0, sx1, sy0, sy1);
                if d2.is_finite() && (if strict { d2 < best_d2 } else { d2 <= best_d2 }) {
                    let Some((tip_sx, tip_sy)) = mapper.map_xy(tip_x, tip_y) else {
                        continue;
                    };
                    best_d2 = d2;
                    strict = true;
                    local = Some(LocalHit {
                        point_index: i,
                        data_x,
                        data_y,
                        screen_x: tip_sx,
                        screen_y: tip_sy,
                        dist_sq: d2,
                        value: Some(h),
                    });
                }
            }
            commit_local_hit(best, local, axis.ax.id, series_index, series, radius_px);
        }
        SeriesSpec::Histogram {
            values,
            bins,
            range,
            density,
            cumulative,
            horizontal,
            ..
        } => {
            let hist = compute_histogram(values, *bins, *range, *density, *cumulative);
            let n = hist.counts.len();
            let base = if *horizontal {
                if matches!(axis.xscale, ScaleKind::Log { .. }) {
                    axis.x_bounds.0.min(axis.x_bounds.1).max(1e-12)
                } else {
                    0.0
                }
            } else if matches!(axis.yscale, ScaleKind::Log { .. }) {
                axis.y_bounds.0.min(axis.y_bounds.1).max(1e-12)
            } else {
                0.0
            };
            for i in 0..n {
                let lo = hist.edges[i];
                let hi = hist.edges[i + 1];
                let h = hist.counts[i];
                let mid = 0.5 * (lo + hi);
                if !lo.is_finite() || !hi.is_finite() || !h.is_finite() {
                    continue;
                }
                let (sx0, sy0, sx1, sy1, data_x, data_y) = if *horizontal {
                    let Some((sx0, sy0)) = mapper.map_xy(base, lo) else {
                        continue;
                    };
                    let Some((sx1, sy1)) = mapper.map_xy(h, hi) else {
                        continue;
                    };
                    (sx0, sy0, sx1, sy1, h, mid)
                } else {
                    let Some((sx0, sy0)) = mapper.map_xy(lo, base) else {
                        continue;
                    };
                    let Some((sx1, sy1)) = mapper.map_xy(hi, h) else {
                        continue;
                    };
                    (sx0, sy0, sx1, sy1, mid, h)
                };
                let d2 = dist_point_to_rect_sq(px, py, sx0, sx1, sy0, sy1);
                if d2.is_finite() && (if strict { d2 < best_d2 } else { d2 <= best_d2 }) {
                    let Some((tip_sx, tip_sy)) = mapper.map_xy(data_x, data_y) else {
                        continue;
                    };
                    best_d2 = d2;
                    strict = true;
                    local = Some(LocalHit {
                        point_index: i,
                        data_x,
                        data_y,
                        screen_x: tip_sx,
                        screen_y: tip_sy,
                        dist_sq: d2,
                        value: Some(h),
                    });
                }
            }
            commit_local_hit(best, local, axis.ax.id, series_index, series, radius_px);
        }
        SeriesSpec::Stem { x, y, baseline, .. } => {
            let n = x.len().min(y.len());
            for i in 0..n {
                if !x[i].is_finite() || !y[i].is_finite() {
                    continue;
                }
                let Some((sx, sy)) = mapper.map_xy(x[i], y[i]) else {
                    continue;
                };
                let mut d2 = (sx - px) * (sx - px) + (sy - py) * (sy - py);
                if baseline.is_finite()
                    && let Some((bx, by)) = mapper.map_xy(x[i], *baseline)
                {
                    let (seg_d2, _) = dist_point_to_segment_sq(px, py, bx, by, sx, sy);
                    d2 = d2.min(seg_d2);
                }
                if d2.is_finite() && (if strict { d2 < best_d2 } else { d2 <= best_d2 }) {
                    best_d2 = d2;
                    strict = true;
                    local = Some(LocalHit {
                        point_index: i,
                        data_x: x[i],
                        data_y: y[i],
                        screen_x: sx,
                        screen_y: sy,
                        dist_sq: d2,
                        value: Some(y[i]),
                    });
                }
            }
            commit_local_hit(best, local, axis.ax.id, series_index, series, radius_px);
        }
        SeriesSpec::ErrorBar { x, y, .. } => {
            let n = x.len().min(y.len());
            for i in 0..n {
                if !x[i].is_finite() || !y[i].is_finite() {
                    continue;
                }
                let Some((mx, my)) = project_mark_xy(axis.ax, x[i], y[i]) else {
                    continue;
                };
                let Some((sx, sy)) = mapper.map_xy(mx, my) else {
                    continue;
                };
                let d2 = (sx - px) * (sx - px) + (sy - py) * (sy - py);
                if d2.is_finite() && (if strict { d2 < best_d2 } else { d2 <= best_d2 }) {
                    best_d2 = d2;
                    strict = true;
                    local = Some(LocalHit {
                        point_index: i,
                        data_x: x[i],
                        data_y: y[i],
                        screen_x: sx,
                        screen_y: sy,
                        dist_sq: d2,
                        value: Some(y[i]),
                    });
                }
            }
            commit_local_hit(best, local, axis.ax.id, series_index, series, radius_px);
        }
        SeriesSpec::FillBetween { x, y1, y2, .. } => {
            let n = x.len().min(y1.len()).min(y2.len());
            for i in 0..n {
                if !x[i].is_finite() || !y1[i].is_finite() || !y2[i].is_finite() {
                    continue;
                }
                let Some((sx1, sy1)) = mapper.map_xy(x[i], y1[i]) else {
                    continue;
                };
                let Some((sx2, sy2)) = mapper.map_xy(x[i], y2[i]) else {
                    continue;
                };
                let (d2, _) = dist_point_to_segment_sq(px, py, sx1, sy1, sx2, sy2);
                if d2.is_finite() && (if strict { d2 < best_d2 } else { d2 <= best_d2 }) {
                    best_d2 = d2;
                    strict = true;
                    local = Some(LocalHit {
                        point_index: i,
                        data_x: x[i],
                        data_y: 0.5 * (y1[i] + y2[i]),
                        screen_x: 0.5 * (sx1 + sx2),
                        screen_y: 0.5 * (sy1 + sy2),
                        dist_sq: d2,
                        value: Some(y2[i] - y1[i]),
                    });
                }
            }
            commit_local_hit(best, local, axis.ax.id, series_index, series, radius_px);
        }
        SeriesSpec::Pie { .. } => {
            hit_test_pie(axis, series_index, series, (px, py), radius_px, best);
        }
        SeriesSpec::Quiver { x, y, u, v, .. } | SeriesSpec::Barbs { x, y, u, v, .. } => {
            let n = x.len().min(y.len());
            for i in 0..n {
                if !x[i].is_finite() || !y[i].is_finite() {
                    continue;
                }
                let Some((mx, my)) = project_mark_xy(axis.ax, x[i], y[i]) else {
                    continue;
                };
                let Some((sx, sy)) = mapper.map_xy(mx, my) else {
                    continue;
                };
                let d2 = (sx - px) * (sx - px) + (sy - py) * (sy - py);
                if d2.is_finite() && (if strict { d2 < best_d2 } else { d2 <= best_d2 }) {
                    best_d2 = d2;
                    strict = true;
                    let mag = match (u.get(i), v.get(i)) {
                        (Some(&ui), Some(&vi)) if ui.is_finite() && vi.is_finite() => {
                            Some(ui.hypot(vi))
                        }
                        _ => None,
                    };
                    local = Some(LocalHit {
                        point_index: i,
                        data_x: x[i],
                        data_y: y[i],
                        screen_x: sx,
                        screen_y: sy,
                        dist_sq: d2,
                        value: mag,
                    });
                }
            }
            commit_local_hit(best, local, axis.ax.id, series_index, series, radius_px);
        }
        SeriesSpec::TriColor { x, y, z, .. } | SeriesSpec::TriContour { x, y, z, .. } => {
            let n = x.len().min(y.len());
            for i in 0..n {
                if !x[i].is_finite() || !y[i].is_finite() {
                    continue;
                }
                let Some((sx, sy)) = mapper.map_xy(x[i], y[i]) else {
                    continue;
                };
                let d2 = (sx - px) * (sx - px) + (sy - py) * (sy - py);
                if d2.is_finite() && (if strict { d2 < best_d2 } else { d2 <= best_d2 }) {
                    best_d2 = d2;
                    strict = true;
                    local = Some(LocalHit {
                        point_index: i,
                        data_x: x[i],
                        data_y: y[i],
                        screen_x: sx,
                        screen_y: sy,
                        dist_sq: d2,
                        value: z.get(i).copied().filter(|v| v.is_finite()),
                    });
                }
            }
            commit_local_hit(best, local, axis.ax.id, series_index, series, radius_px);
        }
        _ => {}
    }
}

fn hit_test_pie(
    axis: &ResolvedAxis<'_>,
    series_index: usize,
    series: &SeriesSpec,
    cursor: (f64, f64),
    radius_px: f64,
    best: &mut Option<MarkHit>,
) {
    let SeriesSpec::Pie {
        values,
        labels,
        explode,
        start_angle_deg,
        ..
    } = series
    else {
        return;
    };
    let (px, py) = cursor;
    let kind = series_kind_name(series);
    let label = series.label().map(str::to_string);
    let total: f64 = values
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    if total <= 0.0 || !total.is_finite() {
        return;
    }
    let pb = axis.plot_box;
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

    let mut cur_deg = if start_angle_deg.is_finite() {
        *start_angle_deg
    } else {
        0.0
    };

    for (i, &val) in values.iter().enumerate() {
        if !val.is_finite() || val <= 0.0 {
            continue;
        }
        let frac = val / total;
        let sweep_deg = frac * 360.0;
        let mid_deg = cur_deg + 0.5 * sweep_deg;
        let amid = mid_deg.to_radians();
        let exp_dist = explode
            .get(i)
            .copied()
            .filter(|e| e.is_finite() && *e > 0.0)
            .unwrap_or(0.0)
            * base_r;
        let wcx = cx + exp_dist * amid.cos();
        let wcy = cy - exp_dist * amid.sin();

        let dx = px - wcx;
        let dy = wcy - py;
        let r = dx.hypot(dy);
        let ang_deg = dy.atan2(dx).to_degrees();
        let rel_deg = (ang_deg - cur_deg).rem_euclid(360.0);

        let dist = if rel_deg <= sweep_deg && r <= base_r {
            0.0
        } else if rel_deg <= sweep_deg {
            r - base_r
        } else {
            let a0 = cur_deg.to_radians();
            let a1 = (cur_deg + sweep_deg).to_radians();
            let (d0, _) = dist_point_to_segment(
                px,
                py,
                wcx,
                wcy,
                wcx + base_r * a0.cos(),
                wcy - base_r * a0.sin(),
            );
            let (d1, _) = dist_point_to_segment(
                px,
                py,
                wcx,
                wcy,
                wcx + base_r * a1.cos(),
                wcy - base_r * a1.sin(),
            );
            d0.min(d1)
        };

        let centroid_r = 0.6 * base_r;
        let wedge_label = labels
            .get(i)
            .filter(|s| !s.is_empty())
            .cloned()
            .or_else(|| label.clone());

        try_update_best(
            best,
            MarkHit {
                axes_id: axis.ax.id,
                series_index,
                series_label: wedge_label,
                series_kind: kind.to_string(),
                point_index: i,
                data_x: mid_deg,
                data_y: frac * 100.0,
                screen_x: wcx + centroid_r * amid.cos(),
                screen_y: wcy - centroid_r * amid.sin(),
                distance_px: dist,
                value: Some(val),
            },
            radius_px,
        );

        cur_deg += sweep_deg;
    }
}
