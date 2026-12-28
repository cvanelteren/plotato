use crate::spec::{AxesSpec, SeriesSpec};
use plotato_style::{Color, MarkerShape, Theme};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::VecDeque;

/// Configuration for a native categorical beeswarm scatter plot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeeswarmConfig {
    /// Maximum total width of each swarm band (default `0.72`).
    pub max_width: f64,
    /// Marker area in `pt^2` (default `22.0`).
    pub marker_size: f64,
    /// Marker fill opacity in `[0.0, 1.0]` (default `0.85`).
    pub alpha: f32,
    /// Optional explicit marker radius in category-offset units.
    /// When `None`, collision radii are derived automatically from `marker_size` and data span.
    pub point_radius: Option<f64>,
    /// When `true`, draw horizontal beeswarms (values on x, categories on y).
    /// When `false` (default), draw vertical beeswarms (categories on x, values on y).
    pub horizontal: bool,
    /// Deterministic tie-breaking seed for symmetric left/right candidate selection.
    pub seed: u64,
    /// Optional explicit category centers (must match group count when set; defaults to `0.0, 1.0, ...`).
    pub positions: Option<Vec<f64>>,
    /// Optional per-group fill colors (cycles if shorter than groups; defaults to axes/theme color cycle).
    pub colors: Option<Vec<Color>>,
    /// Optional marker edge stroke color.
    pub edgecolor: Option<Color>,
    /// Marker edge stroke width in pt (`<= 0.0` defaults to `0.6` when `edgecolor` is set, else `0.0`).
    pub edgewidth: f64,
    /// Marker shape (default [`MarkerShape::Circle`]).
    pub marker: MarkerShape,
}

impl Default for BeeswarmConfig {
    fn default() -> Self {
        Self {
            max_width: 0.72,
            marker_size: 22.0,
            alpha: 0.85,
            point_radius: None,
            horizontal: false,
            seed: 0,
            positions: None,
            colors: None,
            edgecolor: None,
            edgewidth: 0.0,
            marker: MarkerShape::Circle,
        }
    }
}

/// Deterministic SplitMix64 PRNG for symmetric candidate tie-breaking with zero external dependencies.
#[inline]
pub(super) fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Compare two beeswarm offset candidates using the exact Clarke-Eklund tie-breaking order:
/// smallest `|c|`, then preferred side (`c * side_pref >= 0.0`), then `total_cmp`.
#[inline]
fn is_better_beeswarm_candidate(cand: f64, best: f64, side_pref: f64) -> bool {
    match cand.abs().total_cmp(&best.abs()) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => {
            let pa = if cand * side_pref >= 0.0 { 0u8 } else { 1u8 };
            let pb = if best * side_pref >= 0.0 { 0u8 } else { 1u8 };
            pa.cmp(&pb).then_with(|| cand.total_cmp(&best)) == Ordering::Less
        }
    }
}

/// Compute deterministic Clarke-Eklund collision-avoiding swarm offsets using explicit
/// elliptical separation radii `(rx, ry)` in `(offset, value)` space.
///
/// Returned offsets align 1:1 with `values` in original input order and are clamped
/// to `[-half_width, half_width]`. Non-finite values receive offset `0.0`.
pub fn compute_beeswarm_offsets_elliptical(
    values: &[f64],
    half_width: f64,
    rx: f64,
    ry: f64,
    seed: u64,
) -> Vec<f64> {
    const COLLISION_THRESH: f64 = 1.0 - 1e-6;
    const MAX_X_BUCKETS: usize = 1024;
    const GRID_N: usize = 25;

    let n = values.len();
    let mut offsets = vec![0.0_f64; n];
    if n == 0 {
        return offsets;
    }

    let half_w = if half_width.is_finite() && half_width > 0.0 {
        half_width
    } else {
        0.36
    };
    let rx_eff = if rx.is_finite() && rx > 1e-12 {
        rx
    } else {
        (half_w * 0.1).max(1e-6)
    };
    let ry_eff = if ry.is_finite() && ry > 1e-12 {
        ry
    } else {
        1e-6
    };

    let mut finite: Vec<(usize, f64)> = values
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, v)| v.is_finite())
        .collect();
    if finite.is_empty() {
        return offsets;
    }

    // Deterministic ascending order by value, breaking exact ties by original index.
    finite.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    // Spatial x-buckets covering `[-half_w, half_w]` with bucket width strictly >= `rx_eff`.
    // Any active point colliding with candidate `c` (|c - oj| < rx_eff) MUST lie in
    // bucket `b(c) - 1`, `b(c)`, or `b(c) + 1`.
    let span_x = 2.0 * half_w;
    let bucket_w = (rx_eff * 1.000_001).max(span_x / MAX_X_BUCKETS as f64);
    let inv_bucket_w = 1.0 / bucket_w;
    let num_buckets = ((span_x * inv_bucket_w).ceil() as usize).clamp(1, MAX_X_BUCKETS);
    let bucket_idx = |x: f64| -> usize {
        let idx = ((x + half_w) * inv_bucket_w).floor() as isize;
        idx.clamp(0, (num_buckets - 1) as isize) as usize
    };

    let mut x_buckets: Vec<VecDeque<usize>> = vec![VecDeque::new(); num_buckets];
    let mut placed_val: Vec<f64> = Vec::with_capacity(finite.len());
    let mut placed_off: Vec<f64> = Vec::with_capacity(finite.len());
    let mut placed_bucket: Vec<usize> = Vec::with_capacity(finite.len());
    let mut fast_forbidden: Vec<(f64, f64)> = Vec::new();
    let mut fast_merged: Vec<(f64, f64)> = Vec::new();
    let mut rng_state = seed ^ 0xa076_1d64_78bd_642f;
    let mut win_start = 0usize;
    let cand_scale = rx_eff * 1.02;
    let center_bucket = bucket_idx(0.0);
    let max_center_dist = center_bucket.max(num_buckets - 1 - center_bucket);

    for &(orig_idx, vi) in &finite {
        // Advance sliding y-window past already-placed points further than `ry_eff` below `vi`.
        while win_start < placed_val.len() && (vi - placed_val[win_start]).abs() >= ry_eff {
            let b = placed_bucket[win_start];
            let popped = x_buckets[b].pop_front();
            debug_assert_eq!(popped, Some(win_start));
            win_start += 1;
        }

        let collides_at =
            |c: f64, buckets: &[VecDeque<usize>], p_val: &[f64], p_off: &[f64]| -> bool {
                let b = bucket_idx(c);
                let b_lo = b.saturating_sub(1);
                let b_hi = (b + 1).min(num_buckets - 1);
                for bucket in &buckets[b_lo..=b_hi] {
                    for &j in bucket.iter().rev() {
                        let dy = (vi - p_val[j]) / ry_eff;
                        let dy2 = dy * dy;
                        if dy2 >= COLLISION_THRESH {
                            // Bucket is ordered by ascending `p_val`, so earlier entries have >= dy.
                            break;
                        }
                        let dx = (c - p_off[j]) / rx_eff;
                        if dx * dx + dy2 < COLLISION_THRESH {
                            return true;
                        }
                    }
                }
                false
            };

        let win_len = placed_val.len() - win_start;
        let best = if win_len == 0 {
            0.0
        } else {
            // Advance deterministic PRNG identically for every non-empty window.
            let side_pref = if (splitmix64_next(&mut rng_state) & 1) == 0 {
                1.0
            } else {
                -1.0
            };

            if !collides_at(0.0, &x_buckets, &placed_val, &placed_off) {
                0.0
            } else {
                // When the active window is dense, build a compact conservative forbidden-interval
                // union from the most recent points (smallest `dy`, widest forbidden span) per bucket.
                // This detects fully saturated rows in O(num_buckets) without scanning the full window.
                fast_merged.clear();
                let mut fully_blocked = false;
                if win_len > num_buckets {
                    fast_forbidden.clear();
                    for bucket in &x_buckets {
                        for &j in bucket.iter().rev().take(2) {
                            let dy_norm = (vi - placed_val[j]).abs() / ry_eff;
                            let dy2 = dy_norm * dy_norm;
                            if dy2 >= COLLISION_THRESH {
                                break;
                            }
                            let fdx = (COLLISION_THRESH - dy2).sqrt() * rx_eff * (1.0 - 1e-9);
                            if fdx > 0.0 {
                                let oj = placed_off[j];
                                fast_forbidden.push((oj - fdx, oj + fdx));
                            }
                        }
                    }
                    fast_forbidden.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    for &(l, r) in &fast_forbidden {
                        if let Some(last) = fast_merged.last_mut()
                            && l <= last.1
                        {
                            if r > last.1 {
                                last.1 = r;
                            }
                        } else {
                            fast_merged.push((l, r));
                        }
                    }
                    fully_blocked = fast_merged.iter().any(|&(l, r)| l < -half_w && r > half_w);
                }

                let mut chosen: Option<f64> = None;

                if !fully_blocked {
                    // Outward bucket ring sweep from `x = 0.0`: finds the exact minimum-|c|
                    // collision-free tangent candidate and stops as soon as no unvisited bucket
                    // can possibly generate a candidate closer to 0.0.
                    for dist in 0..=max_center_dist {
                        let left_b = (dist <= center_bucket).then(|| center_bucket - dist);
                        let right_b = (dist > 0 && center_bucket + dist < num_buckets)
                            .then(|| center_bucket + dist);
                        for b_opt in [left_b, right_b] {
                            let Some(bi) = b_opt else { continue };
                            for &j in x_buckets[bi].iter().rev() {
                                let dv = (vi - placed_val[j]).abs();
                                let dy_norm = dv / ry_eff;
                                let rem = (1.0 - dy_norm * dy_norm).max(0.0).sqrt() * cand_scale;
                                let oj = placed_off[j];
                                for c in [oj + rem, oj - rem] {
                                    if c.abs() > half_w {
                                        continue;
                                    }
                                    if let Some(best_c) = chosen
                                        && !is_better_beeswarm_candidate(c, best_c, side_pref)
                                    {
                                        continue;
                                    }
                                    if !fast_merged.is_empty() {
                                        let pos = fast_merged.partition_point(|&(l, _)| l < c);
                                        if pos > 0 && c < fast_merged[pos - 1].1 {
                                            continue;
                                        }
                                    }
                                    if !collides_at(c, &x_buckets, &placed_val, &placed_off) {
                                        chosen = Some(c);
                                    }
                                }
                            }
                        }

                        if let Some(best_c) = chosen {
                            let left_bound = if dist < center_bucket {
                                let left_hi = -half_w + ((center_bucket - dist) as f64) * bucket_w;
                                (-left_hi).max(0.0)
                            } else {
                                f64::INFINITY
                            };
                            let right_bound = if center_bucket + dist + 1 < num_buckets {
                                let right_lo =
                                    -half_w + ((center_bucket + dist + 1) as f64) * bucket_w;
                                right_lo.max(0.0)
                            } else {
                                f64::INFINITY
                            };
                            let min_unvisited_oj = left_bound.min(right_bound);
                            if best_c.abs() < min_unvisited_oj - cand_scale - 1e-9 * rx_eff {
                                break;
                            }
                        }
                    }
                }

                chosen.unwrap_or_else(|| {
                    // Dense-cluster fallback: pick the position across `[-half_w, half_w]`
                    // maximizing the minimum normalized squared distance to active neighbors,
                    // using outward spatial bucket search with monotonicity and alpha-beta pruning.
                    let mut best_c = 0.0;
                    let mut best_min_d2 = f64::NEG_INFINITY;
                    for k in 0..GRID_N {
                        let frac = k as f64 / (GRID_N - 1) as f64;
                        let c = -half_w + frac * span_x;
                        let b = bucket_idx(c);
                        let max_dist = b.max(num_buckets - 1 - b);
                        let mut min_d2 = f64::INFINITY;
                        let mut pruned = false;

                        'rings: for dist in 0..=max_dist {
                            if dist >= 1 {
                                let min_dx = ((dist - 1) as f64 * bucket_w * (1.0 - 1e-9)) / rx_eff;
                                if min_dx * min_dx >= min_d2 {
                                    break 'rings;
                                }
                            }
                            let left_b = (dist <= b).then(|| b - dist);
                            let right_b = (dist > 0 && b + dist < num_buckets).then(|| b + dist);
                            for b_opt in [left_b, right_b] {
                                let Some(bi) = b_opt else { continue };
                                for &j in x_buckets[bi].iter().rev() {
                                    let dy = (vi - placed_val[j]) / ry_eff;
                                    let dy2 = dy * dy;
                                    if dy2 >= min_d2 {
                                        // Ascending `placed_val` means all earlier points have >= dy2.
                                        break;
                                    }
                                    let dx = (c - placed_off[j]) / rx_eff;
                                    let d2 = dx * dx + dy2;
                                    if d2 < min_d2 {
                                        min_d2 = d2;
                                        if min_d2 <= best_min_d2 {
                                            pruned = true;
                                            break 'rings;
                                        }
                                    }
                                }
                            }
                        }

                        if !pruned && min_d2 > best_min_d2 {
                            best_min_d2 = min_d2;
                            best_c = c;
                        }
                    }
                    best_c
                })
            }
        };

        let pt_idx = placed_val.len();
        let b = bucket_idx(best);
        placed_val.push(vi);
        placed_off.push(best);
        placed_bucket.push(b);
        x_buckets[b].push_back(pt_idx);
        offsets[orig_idx] = best;
    }

    offsets
}

/// Compute deterministic collision-avoiding beeswarm offsets for a 1D slice of `values`.
///
/// Offsets are returned in the original order of `values` and bounded within
/// `[-max_width / 2, max_width / 2]`. `point_radius` specifies the marker radius in
/// offset units (center-to-center separation is `2 * point_radius`), and value-axis
/// collision spacing scales automatically with the finite span of `values`.
pub fn compute_beeswarm_offsets(values: &[f64], max_width: f64, point_radius: f64) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    let eff_w = if max_width.is_finite() && max_width > 0.0 {
        max_width
    } else {
        0.72
    };
    let half_w = (0.5 * eff_w).max(1e-6);
    let r = if point_radius.is_finite() && point_radius > 0.0 {
        point_radius
    } else {
        0.04 * eff_w
    };
    let rx = (2.0 * r).max(1e-6);

    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    let val_span = if min_v.is_finite() && max_v.is_finite() {
        max_v - min_v
    } else {
        0.0
    };
    let ry = if val_span > 1e-12 {
        (rx / eff_w).clamp(0.01, 0.5) * val_span
    } else {
        rx
    };

    compute_beeswarm_offsets_elliptical(values, half_w, rx, ry, 0)
}

/// Emit deterministic collision-avoiding beeswarm scatter series and category ticks
/// natively into `ax` using the default [`Theme::ultraplot`] color cycle.
pub fn apply_beeswarm(ax: &mut AxesSpec, groups: &[(&str, &[f64])], cfg: &BeeswarmConfig) {
    let theme = Theme::ultraplot();
    apply_beeswarm_with_theme(ax, groups, cfg, &theme);
}

/// Emit deterministic collision-avoiding beeswarm scatter series and category ticks
/// natively into `ax` using the provided `theme` for cycle colors and defaults.
pub fn apply_beeswarm_with_theme(
    ax: &mut AxesSpec,
    groups: &[(&str, &[f64])],
    cfg: &BeeswarmConfig,
    theme: &Theme,
) {
    let n_groups = groups.len();
    if n_groups == 0 {
        return;
    }

    let positions: Vec<f64> = match &cfg.positions {
        Some(pos) if pos.len() == n_groups => pos.clone(),
        _ => (0..n_groups).map(|i| i as f64).collect(),
    };

    let clean_groups: Vec<Vec<f64>> = groups
        .iter()
        .map(|&(_, vals)| vals.iter().copied().filter(|v| v.is_finite()).collect())
        .collect();

    let mut g_min = f64::INFINITY;
    let mut g_max = f64::NEG_INFINITY;
    for g in &clean_groups {
        for &v in g {
            g_min = g_min.min(v);
            g_max = g_max.max(v);
        }
    }
    if !g_min.is_finite() || !g_max.is_finite() {
        return;
    }

    let val_span = (g_max - g_min).max(1e-6);
    let eff_w = if cfg.max_width.is_finite() && cfg.max_width > 0.0 {
        cfg.max_width
    } else {
        0.72
    };
    let half_w = (0.5 * eff_w).max(0.05);
    let marker_area = if cfg.marker_size.is_finite() && cfg.marker_size > 0.0 {
        cfg.marker_size
    } else {
        22.0
    };

    let (rx, ry) = if let Some(r) = cfg.point_radius
        && r.is_finite()
        && r > 0.0
    {
        let rx = (2.0 * r).max(1e-6);
        let ry = if g_max - g_min > 1e-12 {
            (rx / eff_w).clamp(0.01, 0.5) * val_span
        } else {
            rx
        };
        (rx, ry)
    } else {
        let d_frac = (marker_area.max(1.0).sqrt() / 155.0).clamp(0.015, 0.085);
        let ry = d_frac * val_span * 1.15;
        let rx_unit = if positions.len() > 1 {
            let p_min = positions.iter().copied().fold(f64::INFINITY, f64::min);
            let p_max = positions.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (p_max - p_min).max(1e-6) / (n_groups - 1) as f64
        } else {
            1.0
        };
        let rx = (d_frac * rx_unit * (0.42 * n_groups as f64).max(1.3))
            .max(0.015)
            .min(half_w * 0.45);
        (rx, ry)
    };

    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let edgewidth = if cfg.edgewidth.is_finite() && cfg.edgewidth > 0.0 {
        cfg.edgewidth
    } else if cfg.edgecolor.is_some() {
        0.6
    } else {
        0.0
    };

    for (g_idx, (clean, &pos)) in clean_groups.iter().zip(positions.iter()).enumerate() {
        if clean.is_empty() {
            continue;
        }
        let offsets = compute_beeswarm_offsets_elliptical(
            clean,
            half_w,
            rx,
            ry,
            cfg.seed.wrapping_add(g_idx as u64),
        );
        let (x, y) = if cfg.horizontal {
            (
                clean.clone(),
                offsets.iter().map(|&off| pos + off).collect::<Vec<f64>>(),
            )
        } else {
            (
                offsets.iter().map(|&off| pos + off).collect::<Vec<f64>>(),
                clean.clone(),
            )
        };

        let color = match &cfg.colors {
            Some(cols) if !cols.is_empty() => cols[g_idx % cols.len()],
            _ => ax.next_cycle_color(theme),
        };
        let label_str = groups[g_idx].0;
        let label = (!label_str.is_empty()).then(|| label_str.to_string());
        let zorder = ax.series.len() as i32;

        ax.series.push(SeriesSpec::Scatter {
            x,
            y,
            sizes: vec![marker_area],
            color,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: cfg.marker,
            edgecolor: cfg.edgecolor,
            edgewidth,
            alpha,
            label,
            zorder,
            source_len: None,
            source_indices: None,
        });
    }

    let any_label = groups.iter().any(|&(lbl, _)| !lbl.is_empty());
    if any_label {
        let labels: Vec<String> = groups.iter().map(|&(lbl, _)| lbl.to_string()).collect();
        if cfg.horizontal {
            ax.config.yticks = Some(positions);
            ax.config.yticklabels = Some(labels);
        } else {
            ax.config.xticks = Some(positions);
            ax.config.xticklabels = Some(labels);
        }
    }
}
