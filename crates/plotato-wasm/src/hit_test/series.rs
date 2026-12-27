use super::resolve::{
    ResolvedAxis, data_to_screen_resolved, dist_point_to_rect, dist_point_to_segment,
    project_mark_xy, try_update_best,
};
use super::{MarkHit, series_kind_name};
use plotato_core::{ScaleKind, SeriesSpec, compute_histogram};

pub(super) fn hit_test_series_on_axis(
    axis: &ResolvedAxis<'_>,
    series_index: usize,
    series: &SeriesSpec,
    px: f64,
    py: f64,
    radius_px: f64,
    best: &mut Option<MarkHit>,
) {
    let kind = series_kind_name(series);
    let label = series.label().map(str::to_string);

    match series {
        SeriesSpec::Scatter {
            x,
            y,
            c_values,
            source_indices,
            ..
        } => {
            let n = x.len().min(y.len());
            for i in 0..n {
                if !x[i].is_finite() || !y[i].is_finite() {
                    continue;
                }
                let Some((mx, my)) = project_mark_xy(axis.ax, x[i], y[i]) else {
                    continue;
                };
                let Some((sx, sy)) = data_to_screen_resolved(axis, mx, my) else {
                    continue;
                };
                let dist = (sx - px).hypot(sy - py);
                let pt_idx = source_indices
                    .as_ref()
                    .and_then(|v| v.get(i).copied())
                    .unwrap_or(i);
                let val = c_values
                    .as_ref()
                    .and_then(|cv| cv.get(i).copied())
                    .filter(|v| v.is_finite())
                    .or(Some(y[i]));
                try_update_best(
                    best,
                    MarkHit {
                        axes_id: axis.ax.id,
                        series_index,
                        series_label: label.clone(),
                        series_kind: kind.to_string(),
                        point_index: pt_idx,
                        data_x: x[i],
                        data_y: y[i],
                        screen_x: sx,
                        screen_y: sy,
                        distance_px: dist,
                        value: val,
                    },
                    radius_px,
                );
            }
        }
        SeriesSpec::Line { x, y, .. } => {
            let n = x.len().min(y.len());
            let mut prev: Option<(usize, f64, f64, f64, f64)> = None;
            for i in 0..n {
                if !x[i].is_finite() || !y[i].is_finite() {
                    prev = None;
                    continue;
                }
                let Some((mx, my)) = project_mark_xy(axis.ax, x[i], y[i]) else {
                    prev = None;
                    continue;
                };
                let Some((sx, sy)) = data_to_screen_resolved(axis, mx, my) else {
                    prev = None;
                    continue;
                };
                let vdist = (sx - px).hypot(sy - py);
                try_update_best(
                    best,
                    MarkHit {
                        axes_id: axis.ax.id,
                        series_index,
                        series_label: label.clone(),
                        series_kind: kind.to_string(),
                        point_index: i,
                        data_x: x[i],
                        data_y: y[i],
                        screen_x: sx,
                        screen_y: sy,
                        distance_px: vdist,
                        value: Some(y[i]),
                    },
                    radius_px,
                );
                if let Some((pi, px0, py0, psx, psy)) = prev {
                    let (seg_dist, seg_t) = dist_point_to_segment(px, py, psx, psy, sx, sy);
                    let (use_idx, use_dx, use_dy, use_sx, use_sy) = if seg_t < 0.5 {
                        (pi, px0, py0, psx, psy)
                    } else {
                        (i, x[i], y[i], sx, sy)
                    };
                    try_update_best(
                        best,
                        MarkHit {
                            axes_id: axis.ax.id,
                            series_index,
                            series_label: label.clone(),
                            series_kind: kind.to_string(),
                            point_index: use_idx,
                            data_x: use_dx,
                            data_y: use_dy,
                            screen_x: use_sx,
                            screen_y: use_sy,
                            distance_px: seg_dist,
                            value: Some(use_dy),
                        },
                        radius_px,
                    );
                }
                prev = Some((i, x[i], y[i], sx, sy));
            }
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
                if *horizontal {
                    let Some((sx0, sy0)) = data_to_screen_resolved(axis, b, p - half_w) else {
                        continue;
                    };
                    let Some((sx1, sy1)) = data_to_screen_resolved(axis, top, p + half_w) else {
                        continue;
                    };
                    let Some((tip_sx, tip_sy)) = data_to_screen_resolved(axis, top, p) else {
                        continue;
                    };
                    let dist = dist_point_to_rect(px, py, sx0, sx1, sy0, sy1);
                    try_update_best(
                        best,
                        MarkHit {
                            axes_id: axis.ax.id,
                            series_index,
                            series_label: label.clone(),
                            series_kind: kind.to_string(),
                            point_index: i,
                            data_x: top,
                            data_y: p,
                            screen_x: tip_sx,
                            screen_y: tip_sy,
                            distance_px: dist,
                            value: Some(h),
                        },
                        radius_px,
                    );
                } else {
                    let Some((sx0, sy0)) = data_to_screen_resolved(axis, p - half_w, b) else {
                        continue;
                    };
                    let Some((sx1, sy1)) = data_to_screen_resolved(axis, p + half_w, top) else {
                        continue;
                    };
                    let Some((tip_sx, tip_sy)) = data_to_screen_resolved(axis, p, top) else {
                        continue;
                    };
                    let dist = dist_point_to_rect(px, py, sx0, sx1, sy0, sy1);
                    try_update_best(
                        best,
                        MarkHit {
                            axes_id: axis.ax.id,
                            series_index,
                            series_label: label.clone(),
                            series_kind: kind.to_string(),
                            point_index: i,
                            data_x: p,
                            data_y: top,
                            screen_x: tip_sx,
                            screen_y: tip_sy,
                            distance_px: dist,
                            value: Some(h),
                        },
                        radius_px,
                    );
                }
            }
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
            for i in 0..n {
                let lo = hist.edges[i];
                let hi = hist.edges[i + 1];
                let h = hist.counts[i];
                let mid = 0.5 * (lo + hi);
                if !lo.is_finite() || !hi.is_finite() || !h.is_finite() {
                    continue;
                }
                if *horizontal {
                    let base = if matches!(axis.xscale, ScaleKind::Log { .. }) {
                        axis.x_bounds.0.min(axis.x_bounds.1).max(1e-12)
                    } else {
                        0.0
                    };
                    let Some((sx0, sy0)) = data_to_screen_resolved(axis, base, lo) else {
                        continue;
                    };
                    let Some((sx1, sy1)) = data_to_screen_resolved(axis, h, hi) else {
                        continue;
                    };
                    let Some((tip_sx, tip_sy)) = data_to_screen_resolved(axis, h, mid) else {
                        continue;
                    };
                    let dist = dist_point_to_rect(px, py, sx0, sx1, sy0, sy1);
                    try_update_best(
                        best,
                        MarkHit {
                            axes_id: axis.ax.id,
                            series_index,
                            series_label: label.clone(),
                            series_kind: kind.to_string(),
                            point_index: i,
                            data_x: h,
                            data_y: mid,
                            screen_x: tip_sx,
                            screen_y: tip_sy,
                            distance_px: dist,
                            value: Some(h),
                        },
                        radius_px,
                    );
                } else {
                    let base = if matches!(axis.yscale, ScaleKind::Log { .. }) {
                        axis.y_bounds.0.min(axis.y_bounds.1).max(1e-12)
                    } else {
                        0.0
                    };
                    let Some((sx0, sy0)) = data_to_screen_resolved(axis, lo, base) else {
                        continue;
                    };
                    let Some((sx1, sy1)) = data_to_screen_resolved(axis, hi, h) else {
                        continue;
                    };
                    let Some((tip_sx, tip_sy)) = data_to_screen_resolved(axis, mid, h) else {
                        continue;
                    };
                    let dist = dist_point_to_rect(px, py, sx0, sx1, sy0, sy1);
                    try_update_best(
                        best,
                        MarkHit {
                            axes_id: axis.ax.id,
                            series_index,
                            series_label: label.clone(),
                            series_kind: kind.to_string(),
                            point_index: i,
                            data_x: mid,
                            data_y: h,
                            screen_x: tip_sx,
                            screen_y: tip_sy,
                            distance_px: dist,
                            value: Some(h),
                        },
                        radius_px,
                    );
                }
            }
        }
        SeriesSpec::Stem { x, y, baseline, .. } => {
            let n = x.len().min(y.len());
            for i in 0..n {
                if !x[i].is_finite() || !y[i].is_finite() {
                    continue;
                }
                let Some((sx, sy)) = data_to_screen_resolved(axis, x[i], y[i]) else {
                    continue;
                };
                let mut dist = (sx - px).hypot(sy - py);
                if baseline.is_finite()
                    && let Some((bx, by)) = data_to_screen_resolved(axis, x[i], *baseline)
                {
                    let (seg_dist, _) = dist_point_to_segment(px, py, bx, by, sx, sy);
                    dist = dist.min(seg_dist);
                }
                try_update_best(
                    best,
                    MarkHit {
                        axes_id: axis.ax.id,
                        series_index,
                        series_label: label.clone(),
                        series_kind: kind.to_string(),
                        point_index: i,
                        data_x: x[i],
                        data_y: y[i],
                        screen_x: sx,
                        screen_y: sy,
                        distance_px: dist,
                        value: Some(y[i]),
                    },
                    radius_px,
                );
            }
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
                let Some((sx, sy)) = data_to_screen_resolved(axis, mx, my) else {
                    continue;
                };
                let dist = (sx - px).hypot(sy - py);
                try_update_best(
                    best,
                    MarkHit {
                        axes_id: axis.ax.id,
                        series_index,
                        series_label: label.clone(),
                        series_kind: kind.to_string(),
                        point_index: i,
                        data_x: x[i],
                        data_y: y[i],
                        screen_x: sx,
                        screen_y: sy,
                        distance_px: dist,
                        value: Some(y[i]),
                    },
                    radius_px,
                );
            }
        }
        SeriesSpec::FillBetween { x, y1, y2, .. } => {
            let n = x.len().min(y1.len()).min(y2.len());
            for i in 0..n {
                if !x[i].is_finite() || !y1[i].is_finite() || !y2[i].is_finite() {
                    continue;
                }
                let ym = 0.5 * (y1[i] + y2[i]);
                let Some((sx1, sy1)) = data_to_screen_resolved(axis, x[i], y1[i]) else {
                    continue;
                };
                let Some((sx2, sy2)) = data_to_screen_resolved(axis, x[i], y2[i]) else {
                    continue;
                };
                let (dist, _) = dist_point_to_segment(px, py, sx1, sy1, sx2, sy2);
                try_update_best(
                    best,
                    MarkHit {
                        axes_id: axis.ax.id,
                        series_index,
                        series_label: label.clone(),
                        series_kind: kind.to_string(),
                        point_index: i,
                        data_x: x[i],
                        data_y: ym,
                        screen_x: 0.5 * (sx1 + sx2),
                        screen_y: 0.5 * (sy1 + sy2),
                        distance_px: dist,
                        value: Some(y2[i] - y1[i]),
                    },
                    radius_px,
                );
            }
        }
        SeriesSpec::Pie {
            values,
            labels,
            explode,
            start_angle_deg,
            ..
        } => {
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
        SeriesSpec::Quiver { x, y, u, v, .. } | SeriesSpec::Barbs { x, y, u, v, .. } => {
            let n = x.len().min(y.len());
            for i in 0..n {
                if !x[i].is_finite() || !y[i].is_finite() {
                    continue;
                }
                let Some((mx, my)) = project_mark_xy(axis.ax, x[i], y[i]) else {
                    continue;
                };
                let Some((sx, sy)) = data_to_screen_resolved(axis, mx, my) else {
                    continue;
                };
                let mag = match (u.get(i), v.get(i)) {
                    (Some(&ui), Some(&vi)) if ui.is_finite() && vi.is_finite() => {
                        Some(ui.hypot(vi))
                    }
                    _ => None,
                };
                try_update_best(
                    best,
                    MarkHit {
                        axes_id: axis.ax.id,
                        series_index,
                        series_label: label.clone(),
                        series_kind: kind.to_string(),
                        point_index: i,
                        data_x: x[i],
                        data_y: y[i],
                        screen_x: sx,
                        screen_y: sy,
                        distance_px: (sx - px).hypot(sy - py),
                        value: mag,
                    },
                    radius_px,
                );
            }
        }
        SeriesSpec::TriColor { x, y, z, .. } | SeriesSpec::TriContour { x, y, z, .. } => {
            let n = x.len().min(y.len());
            for i in 0..n {
                if !x[i].is_finite() || !y[i].is_finite() {
                    continue;
                }
                let Some((sx, sy)) = data_to_screen_resolved(axis, x[i], y[i]) else {
                    continue;
                };
                try_update_best(
                    best,
                    MarkHit {
                        axes_id: axis.ax.id,
                        series_index,
                        series_label: label.clone(),
                        series_kind: kind.to_string(),
                        point_index: i,
                        data_x: x[i],
                        data_y: y[i],
                        screen_x: sx,
                        screen_y: sy,
                        distance_px: (sx - px).hypot(sy - py),
                        value: z.get(i).copied().filter(|v| v.is_finite()),
                    },
                    radius_px,
                );
            }
        }
        _ => {}
    }
}
