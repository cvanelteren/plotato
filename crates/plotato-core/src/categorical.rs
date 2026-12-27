//! Native categorical plot geometry and layout in pure Rust.
//!
//! Provides deterministic Clarke-Eklund collision-avoiding **beeswarm** placement
//! and dodged **grouped boxplot** / **grouped violin** layout that emit native
//! [`SeriesSpec::Scatter`], [`SeriesSpec::BoxPlot`], and [`SeriesSpec::ViolinPlot`]
//! primitives into [`AxesSpec`], so every Plotato backend (`wgpu`, SVG, PDF,
//! Typst, HTML) renders them identically.

use crate::spec::{AxesSpec, BoxGroupData, SeriesSpec, ViolinGroupData, ViolinSide};
use crate::stats::compute_dodged_offsets;
use plotato_style::{Color, HatchPattern, MarkerShape, Theme};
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

/// Computed dodged geometry for a grouped categorical plot with `n_categories`
/// categories and `n_hues` hue subgroups per category.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupedSeriesLayout {
    /// Base tick coordinate for each category (length `n_categories`).
    pub category_centers: Vec<f64>,
    /// Per-hue offset relative to each category center (length `n_hues`).
    pub hue_offsets: Vec<f64>,
    /// Dodged center coordinates indexed as `positions[hue_idx][cat_idx]`
    /// (`n_hues` vectors, each of length `n_categories`).
    pub positions: Vec<Vec<f64>>,
    /// Width of each individual dodged box, violin, or bar.
    pub item_width: f64,
}

impl GroupedSeriesLayout {
    /// Build a dodged layout centered at `0.0, 1.0, ..., (n_categories - 1) as f64`.
    pub fn new(n_categories: usize, n_hues: usize, group_width: f64) -> Self {
        let centers = (0..n_categories).map(|i| i as f64).collect();
        Self::with_centers(centers, n_hues, group_width)
    }

    /// Build a dodged layout using explicit `category_centers`.
    pub fn with_centers(category_centers: Vec<f64>, n_hues: usize, group_width: f64) -> Self {
        let width = if group_width.is_finite() && group_width > 0.0 {
            group_width
        } else {
            0.8
        };
        if category_centers.is_empty() || n_hues == 0 {
            return Self {
                category_centers,
                hue_offsets: Vec::new(),
                positions: Vec::new(),
                item_width: width * 0.9,
            };
        }
        let (hue_offsets, item_width) = compute_dodged_offsets(n_hues, width);
        let positions = hue_offsets
            .iter()
            .map(|&off| category_centers.iter().map(|&c| c + off).collect())
            .collect();
        Self {
            category_centers,
            hue_offsets,
            positions,
            item_width,
        }
    }
}

/// Configuration for a native grouped (dodged) boxplot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupedBoxConfig {
    /// Total width occupied by all hue boxes within a single category (default `0.78`).
    pub group_width: f64,
    /// Draw horizontal boxes when `true` (default `false`).
    pub horizontal: bool,
    /// Show outlier flier markers (default `true`).
    pub show_fliers: bool,
    /// Show mean markers (default `false`).
    pub show_means: bool,
    /// Box fill opacity in `[0.0, 1.0]` (default `0.8`).
    pub alpha: f32,
    /// Optional explicit category center coordinates (defaults to `0.0, 1.0, ...`).
    pub category_centers: Option<Vec<f64>>,
    /// Optional per-hue fill colors (defaults to axes/theme color cycle).
    pub colors: Option<Vec<Color>>,
    /// Optional box border color (defaults to `theme.axes_edgecolor`).
    pub edgecolor: Option<Color>,
    /// Hatch pattern applied to each box (default [`HatchPattern::None`]).
    pub hatch: HatchPattern,
    /// Optional explicit z-order for emitted series (`None` appends sequentially).
    pub zorder: Option<i32>,
}

impl Default for GroupedBoxConfig {
    fn default() -> Self {
        Self {
            group_width: 0.78,
            horizontal: false,
            show_fliers: true,
            show_means: false,
            alpha: 0.8,
            category_centers: None,
            colors: None,
            edgecolor: None,
            hatch: HatchPattern::None,
            zorder: None,
        }
    }
}

/// Configuration for a native grouped (dodged) violin plot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupedViolinConfig {
    /// Total width occupied by all hue violins within a single category (default `0.80`).
    pub group_width: f64,
    /// Draw horizontal violins when `true` (default `false`).
    pub horizontal: bool,
    /// Which side(s) of each violin KDE body to draw (default [`ViolinSide::Both`]).
    #[serde(default)]
    pub side: ViolinSide,
    /// When `true` and there are exactly 2 hue groups, draw paired back-to-back
    /// half-violins (`Low` + `High`) sharing each category center (default `false`).
    #[serde(default)]
    pub split: bool,
    /// Show inner quartile/whisker box inside each violin (default `true`).
    pub show_box: bool,
    /// Show median indicator inside each violin (default `true`).
    pub show_median: bool,
    /// Violin fill opacity in `[0.0, 1.0]` (default `0.75`).
    pub alpha: f32,
    /// Optional explicit category center coordinates (defaults to `0.0, 1.0, ...`).
    pub category_centers: Option<Vec<f64>>,
    /// Optional per-hue fill colors (defaults to axes/theme color cycle).
    pub colors: Option<Vec<Color>>,
    /// Optional violin border color (defaults to `theme.axes_edgecolor`).
    pub edgecolor: Option<Color>,
    /// Optional explicit z-order for emitted series (`None` appends sequentially).
    pub zorder: Option<i32>,
}

impl Default for GroupedViolinConfig {
    fn default() -> Self {
        Self {
            group_width: 0.80,
            horizontal: false,
            side: ViolinSide::Both,
            split: false,
            show_box: true,
            show_median: true,
            alpha: 0.75,
            category_centers: None,
            colors: None,
            edgecolor: None,
            zorder: None,
        }
    }
}

/// Deterministic SplitMix64 PRNG for symmetric candidate tie-breaking with zero external dependencies.
#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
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

/// Compute dodged positions for `n_categories` categories and `n_hues` hue series
/// occupying `group_width` per category.
///
/// Returns `positions[hue_idx][cat_idx]` (`n_hues` vectors, each of length `n_categories`),
/// centered symmetrically around `0.0, 1.0, ..., (n_categories - 1) as f64`.
pub fn compute_dodged_positions(
    n_categories: usize,
    n_hues: usize,
    group_width: f64,
) -> Vec<Vec<f64>> {
    GroupedSeriesLayout::new(n_categories, n_hues, group_width).positions
}

fn resolve_category_centers(n_categories: usize, custom: Option<&[f64]>) -> Vec<f64> {
    match custom {
        Some(c) if c.len() == n_categories => c.to_vec(),
        _ => (0..n_categories).map(|i| i as f64).collect(),
    }
}

fn apply_category_ticks(
    ax: &mut AxesSpec,
    centers: Vec<f64>,
    categories: &[&str],
    horizontal: bool,
) {
    if centers.is_empty() {
        return;
    }
    let labels: Vec<String> = categories.iter().map(|&c| c.to_string()).collect();
    if horizontal {
        ax.config.yticks = Some(centers);
        ax.config.yticklabels = Some(labels);
    } else {
        ax.config.xticks = Some(centers);
        ax.config.xticklabels = Some(labels);
    }
}

/// Emit native dodged [`SeriesSpec::BoxPlot`] series (one per hue) and category ticks into `ax`.
///
/// `hue_groups` contains `(hue_label, per_category_samples)` pairs where each inner slice
/// corresponds to `categories[cat_idx]`. Empty category slices are skipped gracefully while
/// preserving exact dodged alignment across all hues.
pub fn apply_grouped_boxplot(
    ax: &mut AxesSpec,
    categories: &[&str],
    hue_groups: &[(&str, &[&[f64]])],
    cfg: &GroupedBoxConfig,
    theme: &Theme,
) -> GroupedSeriesLayout {
    let n_categories = categories.len();
    let n_hues = hue_groups.len();
    let centers = resolve_category_centers(n_categories, cfg.category_centers.as_deref());
    let layout = GroupedSeriesLayout::with_centers(centers, n_hues, cfg.group_width);

    if n_categories == 0 || n_hues == 0 {
        return layout;
    }

    let edgecolor = cfg.edgecolor.unwrap_or(theme.axes_edgecolor);
    let alpha = cfg.alpha.clamp(0.0, 1.0);

    for (h_idx, &(hue_label, cat_slices)) in hue_groups.iter().enumerate() {
        let mut sub_groups: Vec<BoxGroupData> = Vec::new();
        let mut sub_positions: Vec<f64> = Vec::new();
        let limit = n_categories.min(cat_slices.len());

        for (c_idx, &samples) in cat_slices.iter().enumerate().take(limit) {
            if !samples.is_empty() {
                sub_groups.push(BoxGroupData {
                    label: None,
                    values: samples.to_vec(),
                });
                sub_positions.push(layout.positions[h_idx][c_idx]);
            }
        }

        if sub_groups.is_empty() {
            continue;
        }

        let color = match &cfg.colors {
            Some(cols) if !cols.is_empty() => cols[h_idx % cols.len()],
            _ => ax.next_cycle_color(theme),
        };
        let label = (!hue_label.is_empty()).then(|| hue_label.to_string());
        let zorder = cfg.zorder.unwrap_or(ax.series.len() as i32);

        ax.series.push(SeriesSpec::BoxPlot {
            groups: sub_groups,
            positions: sub_positions,
            width: layout.item_width,
            horizontal: cfg.horizontal,
            show_fliers: cfg.show_fliers,
            show_means: cfg.show_means,
            color,
            edgecolor,
            alpha,
            label,
            hatch: cfg.hatch,
            zorder,
        });
    }

    apply_category_ticks(
        ax,
        layout.category_centers.clone(),
        categories,
        cfg.horizontal,
    );
    layout
}

/// Emit native dodged [`SeriesSpec::ViolinPlot`] series (one per hue) and category ticks into `ax`.
///
/// `hue_groups` contains `(hue_label, per_category_samples)` pairs where each inner slice
/// corresponds to `categories[cat_idx]`. Empty category slices are skipped gracefully while
/// preserving exact dodged alignment across all hues.
pub fn apply_grouped_violin(
    ax: &mut AxesSpec,
    categories: &[&str],
    hue_groups: &[(&str, &[&[f64]])],
    cfg: &GroupedViolinConfig,
    theme: &Theme,
) -> GroupedSeriesLayout {
    let n_categories = categories.len();
    let n_hues = hue_groups.len();
    let centers = resolve_category_centers(n_categories, cfg.category_centers.as_deref());
    let layout = GroupedSeriesLayout::with_centers(centers, n_hues, cfg.group_width);

    if n_categories == 0 || n_hues == 0 {
        return layout;
    }

    let edgecolor = cfg.edgecolor.unwrap_or(theme.axes_edgecolor);
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let split_pair = cfg.split && n_hues == 2;
    let eff_width = if split_pair {
        cfg.group_width.abs().max(0.05)
    } else {
        layout.item_width
    };

    for (h_idx, &(hue_label, cat_slices)) in hue_groups.iter().enumerate() {
        let mut sub_groups: Vec<ViolinGroupData> = Vec::new();
        let mut sub_positions: Vec<f64> = Vec::new();
        let limit = n_categories.min(cat_slices.len());

        for (c_idx, &samples) in cat_slices.iter().enumerate().take(limit) {
            if !samples.is_empty() {
                sub_groups.push(ViolinGroupData {
                    label: None,
                    values: samples.to_vec(),
                });
                let pos = if split_pair {
                    layout.category_centers[c_idx]
                } else {
                    layout.positions[h_idx][c_idx]
                };
                sub_positions.push(pos);
            }
        }

        if sub_groups.is_empty() {
            continue;
        }

        let color = match &cfg.colors {
            Some(cols) if !cols.is_empty() => cols[h_idx % cols.len()],
            _ => ax.next_cycle_color(theme),
        };
        let label = (!hue_label.is_empty()).then(|| hue_label.to_string());
        let zorder = cfg.zorder.unwrap_or(ax.series.len() as i32);
        let eff_side = if split_pair {
            if h_idx == 0 {
                ViolinSide::Low
            } else {
                ViolinSide::High
            }
        } else {
            cfg.side
        };

        ax.series.push(SeriesSpec::ViolinPlot {
            groups: sub_groups,
            positions: sub_positions,
            width: eff_width,
            horizontal: cfg.horizontal,
            side: eff_side,
            show_box: cfg.show_box,
            show_median: cfg.show_median,
            color,
            edgecolor,
            alpha,
            label,
            zorder,
        });
    }

    apply_category_ticks(
        ax,
        layout.category_centers.clone(),
        categories,
        cfg.horizontal,
    );
    layout
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{FigureSpec, GridCell};

    fn test_axes() -> AxesSpec {
        AxesSpec::new(
            0,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        )
    }

    #[test]
    fn beeswarm_offsets_are_deterministic_bounded_and_collision_free() {
        // Identical values must fan out symmetrically without overlapping
        let tied = [2.5; 9];
        let off1 = compute_beeswarm_offsets(&tied, 0.8, 0.03);
        let off2 = compute_beeswarm_offsets(&tied, 0.8, 0.03);
        assert_eq!(off1, off2, "beeswarm offsets must be deterministic");
        assert_eq!(off1.len(), tied.len());

        for &o in &off1 {
            assert!(o.is_finite());
            assert!(o.abs() <= 0.4 + 1e-12, "offset {o} exceeded half_width 0.4");
        }

        let min_sep = 2.0 * 0.03;
        for i in 0..off1.len() {
            for j in (i + 1)..off1.len() {
                assert!(
                    (off1[i] - off1[j]).abs() >= min_sep - 1e-4,
                    "points {i} and {j} overlap: {} vs {}",
                    off1[i],
                    off1[j]
                );
            }
        }
    }

    #[test]
    fn beeswarm_offsets_preserve_input_order_and_handle_non_finite() {
        let vals = [10.0, f64::NAN, 0.0, 0.0, 5.0, f64::INFINITY, 0.0];
        let offs = compute_beeswarm_offsets(&vals, 0.72, 0.04);
        assert_eq!(offs.len(), vals.len());
        assert_eq!(offs[1], 0.0);
        assert_eq!(offs[5], 0.0);
        // Isolated values (5.0 and 10.0) sit at the center line
        assert_eq!(offs[0], 0.0);
        assert_eq!(offs[4], 0.0);
        // The three zeros (indices 2, 3, 6) spread apart
        assert!((offs[2] - offs[3]).abs() > 0.05);
        assert!((offs[2] - offs[6]).abs() > 0.05);
        assert!((offs[3] - offs[6]).abs() > 0.05);
    }

    #[test]
    fn beeswarm_3000_points_zero_overlap_and_deterministic() {
        // Deterministic pseudo-Gaussian values (3,000 points) via Box-Muller on SplitMix64.
        let mut st = 0x1234_5678_9abc_def0_u64;
        let mut vals = Vec::with_capacity(3000);
        while vals.len() < 3000 {
            let u1 = ((splitmix64_next(&mut st) >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
            let u2 = (splitmix64_next(&mut st) >> 11) as f64 / (1u64 << 53) as f64;
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = std::f64::consts::TAU * u2;
            vals.push(r * theta.cos());
            if vals.len() < 3000 {
                vals.push(r * theta.sin());
            }
        }

        let half_w = 0.4;
        let rx = 0.008;
        let ry = 0.05;
        let offs = compute_beeswarm_offsets_elliptical(&vals, half_w, rx, ry, 42);
        let offs2 = compute_beeswarm_offsets_elliptical(&vals, half_w, rx, ry, 42);
        assert_eq!(offs, offs2, "3,000-point beeswarm must be deterministic");
        assert_eq!(offs.len(), 3000);
        for &o in &offs {
            assert!(o.is_finite());
            assert!(o.abs() <= half_w + 1e-12);
        }

        // Verify zero overlapping pairs across all 3,000 points via sorted y-window sweep.
        let mut order: Vec<usize> = (0..vals.len()).collect();
        order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
        for a_pos in 0..order.len() {
            let ia = order[a_pos];
            for &ib in &order[(a_pos + 1)..] {
                let dy = (vals[ib] - vals[ia]) / ry;
                if dy >= 1.0 {
                    break;
                }
                let dx = (offs[ib] - offs[ia]) / rx;
                let d2 = dx * dx + dy * dy;
                assert!(
                    d2 >= 1.0 - 1e-6,
                    "overlapping pair ({ia}, {ib}): d2={d2:.9} < 1-1e-6"
                );
            }
        }
    }

    #[test]
    fn beeswarm_spatial_buckets_match_quadratic_reference_exactly() {
        fn reference_beeswarm(
            values: &[f64],
            half_w: f64,
            rx_eff: f64,
            ry_eff: f64,
            seed: u64,
        ) -> Vec<f64> {
            let mut offsets = vec![0.0_f64; values.len()];
            let mut finite: Vec<(usize, f64)> = values
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, v)| v.is_finite())
                .collect();
            finite.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

            let mut placed_val: Vec<f64> = Vec::with_capacity(finite.len());
            let mut placed_off: Vec<f64> = Vec::with_capacity(finite.len());
            let mut cands: Vec<f64> = Vec::new();
            let mut rng_state = seed ^ 0xa076_1d64_78bd_642f;
            let mut win_start = 0usize;

            for &(orig_idx, vi) in &finite {
                while win_start < placed_val.len() && (vi - placed_val[win_start]).abs() >= ry_eff {
                    win_start += 1;
                }
                let best = if win_start == placed_val.len() {
                    0.0
                } else {
                    cands.clear();
                    cands.push(0.0);
                    for j in win_start..placed_val.len() {
                        let dv = (vi - placed_val[j]).abs();
                        let dy_norm = dv / ry_eff;
                        let rem = (1.0 - dy_norm * dy_norm).max(0.0).sqrt() * (rx_eff * 1.02);
                        let oj = placed_off[j];
                        cands.push(oj + rem);
                        cands.push(oj - rem);
                    }
                    let side_pref = if (splitmix64_next(&mut rng_state) & 1) == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    cands.sort_by(|a, b| {
                        a.abs().total_cmp(&b.abs()).then_with(|| {
                            let pa = if *a * side_pref >= 0.0 { 0u8 } else { 1u8 };
                            let pb = if *b * side_pref >= 0.0 { 0u8 } else { 1u8 };
                            pa.cmp(&pb).then_with(|| a.total_cmp(b))
                        })
                    });
                    let mut chosen: Option<f64> = None;
                    for &c in &cands {
                        if c.abs() > half_w {
                            continue;
                        }
                        let mut ok = true;
                        for j in win_start..placed_val.len() {
                            let dx = (c - placed_off[j]) / rx_eff;
                            let dy = (vi - placed_val[j]) / ry_eff;
                            if dx * dx + dy * dy < 1.0 - 1e-6 {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            chosen = Some(c);
                            break;
                        }
                    }
                    chosen.unwrap_or_else(|| {
                        const GRID_N: usize = 25;
                        let mut best_c = 0.0;
                        let mut best_min_d2 = f64::NEG_INFINITY;
                        for k in 0..GRID_N {
                            let frac = k as f64 / (GRID_N - 1) as f64;
                            let c = -half_w + frac * (2.0 * half_w);
                            let mut min_d2 = f64::INFINITY;
                            for j in win_start..placed_val.len() {
                                let dx = (c - placed_off[j]) / rx_eff;
                                let dy = (vi - placed_val[j]) / ry_eff;
                                let d2 = dx * dx + dy * dy;
                                if d2 < min_d2 {
                                    min_d2 = d2;
                                }
                            }
                            if min_d2 > best_min_d2 {
                                best_min_d2 = min_d2;
                                best_c = c;
                            }
                        }
                        best_c
                    })
                };
                placed_val.push(vi);
                placed_off.push(best);
                offsets[orig_idx] = best;
            }
            offsets
        }

        // Mixed fixture: tied cluster + pseudo-Gaussian + outliers + NaN/Inf
        let mut st = 0xfeed_face_cafe_beef_u64;
        let mut vals = vec![0.0; 25];
        for _ in 0..220 {
            let u1 = ((splitmix64_next(&mut st) >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
            let u2 = (splitmix64_next(&mut st) >> 11) as f64 / (1u64 << 53) as f64;
            vals.push((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos());
        }
        vals.extend([f64::NAN, 5.0, -5.0, f64::INFINITY, 0.0]);

        for &(half_w, rx, ry, seed) in &[
            (0.4, 0.02, 0.12, 0u64),
            (0.36, 0.06, 0.35, 7u64),
            (0.5, 0.015, 0.08, 99u64),
        ] {
            let got = compute_beeswarm_offsets_elliptical(&vals, half_w, rx, ry, seed);
            let expected = reference_beeswarm(&vals, half_w, rx, ry, seed);
            assert_eq!(
                got, expected,
                "spatial-bucket beeswarm diverged from reference for half_w={half_w}, rx={rx}, ry={ry}, seed={seed}"
            );
        }
    }

    #[test]
    fn apply_beeswarm_emits_scatter_series_and_category_ticks() {
        let mut fig = FigureSpec::subplots(1, 1);
        let g0 = [1.0, 1.02, 1.05, 1.1, 1.12, 1.5, 2.0];
        let g1 = [2.0, 2.01, 2.02, 2.1, 2.5, 2.8];
        let groups: [(&str, &[f64]); 2] = [("Control", &g0), ("Treatment", &g1)];

        apply_beeswarm(&mut fig.axes[0], &groups, &BeeswarmConfig::default());
        fig.validate().expect("valid figure spec");

        let ax = &fig.axes[0];
        assert_eq!(ax.series.len(), 2);
        assert_eq!(ax.config.xticks, Some(vec![0.0, 1.0]));
        assert_eq!(
            ax.config.xticklabels,
            Some(vec!["Control".to_string(), "Treatment".to_string()])
        );
        match &ax.series[0] {
            SeriesSpec::Scatter {
                x, y, label, color, ..
            } => {
                assert_eq!(x.len(), g0.len());
                assert_eq!(y.len(), g0.len());
                assert_eq!(label.as_deref(), Some("Control"));
                assert_ne!(
                    *color,
                    match &ax.series[1] {
                        SeriesSpec::Scatter { color, .. } => *color,
                        _ => unreachable!(),
                    }
                );
            }
            other => panic!("expected Scatter, got {other:?}"),
        }
    }

    #[test]
    fn dodged_positions_are_symmetric_around_category_centers() {
        let pos = compute_dodged_positions(3, 2, 0.8);
        assert_eq!(pos.len(), 2);
        assert_eq!(pos[0].len(), 3);
        assert_eq!(pos[1].len(), 3);

        for c in 0..3 {
            let mid = 0.5 * (pos[0][c] + pos[1][c]);
            assert!((mid - c as f64).abs() < 1e-12);
            assert!((pos[1][c] - pos[0][c] - 0.4).abs() < 1e-12);
        }

        assert!(compute_dodged_positions(0, 2, 0.8).is_empty());
        assert!(compute_dodged_positions(3, 0, 0.8).is_empty());
    }

    #[test]
    fn apply_grouped_boxplot_emits_dodged_series_and_handles_sparse_cells() {
        let mut fig = FigureSpec::subplots(1, 1);
        let theme = fig.effective_theme();
        let cats = ["Alpha", "Beta", "Gamma"];

        let h0_c0 = [1.0, 1.5, 2.0, 2.5, 3.0];
        let h0_c1 = [2.0, 2.5, 3.0, 3.5, 4.0];
        let h0_c2: [f64; 0] = [];
        let h1_c0 = [1.2, 1.8, 2.4, 2.9, 3.6];
        let h1_c1 = [2.2, 2.8, 3.4, 3.9, 4.6];
        let h1_c2 = [3.0, 3.5, 4.0, 4.5, 5.0];

        let h0_slices: [&[f64]; 3] = [&h0_c0, &h0_c1, &h0_c2];
        let h1_slices: [&[f64]; 3] = [&h1_c0, &h1_c1, &h1_c2];
        let hue_groups: [(&str, &[&[f64]]); 2] = [("Pre", &h0_slices), ("Post", &h1_slices)];

        let layout = apply_grouped_boxplot(
            &mut fig.axes[0],
            &cats,
            &hue_groups,
            &GroupedBoxConfig::default(),
            &theme,
        );
        fig.validate().expect("valid figure spec");

        let ax = &fig.axes[0];
        assert_eq!(ax.series.len(), 2);
        assert_eq!(ax.config.xticks, Some(vec![0.0, 1.0, 2.0]));
        assert_eq!(
            ax.config.xticklabels,
            Some(vec![
                "Alpha".to_string(),
                "Beta".to_string(),
                "Gamma".to_string()
            ])
        );

        match &ax.series[0] {
            SeriesSpec::BoxPlot {
                groups,
                positions,
                width,
                label,
                ..
            } => {
                // Sparse cell at index 2 was skipped
                assert_eq!(groups.len(), 2);
                assert_eq!(positions.len(), 2);
                assert!((positions[0] - layout.positions[0][0]).abs() < 1e-12);
                assert!((positions[1] - layout.positions[0][1]).abs() < 1e-12);
                assert!((*width - layout.item_width).abs() < 1e-12);
                assert_eq!(label.as_deref(), Some("Pre"));
            }
            other => panic!("expected BoxPlot, got {other:?}"),
        }

        match &ax.series[1] {
            SeriesSpec::BoxPlot {
                groups,
                positions,
                label,
                ..
            } => {
                assert_eq!(groups.len(), 3);
                assert_eq!(positions.len(), 3);
                assert_eq!(label.as_deref(), Some("Post"));
            }
            other => panic!("expected BoxPlot, got {other:?}"),
        }
    }

    #[test]
    fn apply_grouped_violin_horizontal_sets_yticks_and_emits_violins() {
        let mut ax = test_axes();
        let theme = Theme::ultraplot();
        let cats = ["Low", "High"];
        let s00 = [0.8, 1.0, 1.1, 1.3, 1.5, 1.8];
        let s01 = [1.8, 2.0, 2.2, 2.4, 2.6, 2.9];
        let s10 = [1.2, 1.4, 1.5, 1.7, 2.0, 2.2];
        let s11 = [2.3, 2.5, 2.8, 3.0, 3.2, 3.5];
        let h0: [&[f64]; 2] = [&s00, &s01];
        let h1: [&[f64]; 2] = [&s10, &s11];
        let cfg = GroupedViolinConfig {
            horizontal: true,
            ..GroupedViolinConfig::default()
        };

        let layout = apply_grouped_violin(
            &mut ax,
            &cats,
            &[("Model A", &h0), ("Model B", &h1)],
            &cfg,
            &theme,
        );
        ax.validate().expect("valid axes");

        assert_eq!(ax.series.len(), 2);
        assert_eq!(ax.config.yticks, Some(vec![0.0, 1.0]));
        assert_eq!(
            ax.config.yticklabels,
            Some(vec!["Low".to_string(), "High".to_string()])
        );
        assert!(matches!(
            &ax.series[0],
            SeriesSpec::ViolinPlot {
                horizontal: true,
                width,
                label: Some(lbl),
                ..
            } if (*width - layout.item_width).abs() < 1e-12 && lbl == "Model A"
        ));
    }
}
