//! Fast pure-Rust hierarchical agglomerative clustering and dendrogram layout.
//!
//! Implements NaN/Inf-safe pairwise dissimilarity computation, $O(n^2)$
//! Nearest-Neighbor Chain Lance-Williams agglomerative clustering, deterministic
//! leaf ordering (canonical subtree-size orientation refined by optimal
//! adjacent-pair subtree flipping), and standard [`AxesSpec`] dendrogram emission
//! aligned pixel-for-pixel with Plotato heatmap cells `0..n_leaves`.
//!
//! All plotting primitives emit standard [`crate::spec::SeriesSpec::Line`] nodes into
//! [`AxesSpec`] so SVG, PDF, WGPU, CPU PNG, Typst, and interactive HTML render
//! identically.

use super::clinical_and_struct::{bio_clean_pos, bio_no_spines, bio_push_line};
use crate::CoreError;
use crate::spec::{AxesSpec, StepMode};
use plotato_style::{Color, LineStyle, Theme};
use serde::{Deserialize, Serialize};

/// Pairwise observation dissimilarity metric for hierarchical clustering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum DistanceMetric {
    /// $L_2$ Euclidean distance (with pairwise-complete scaling when NaN/Inf values occur).
    #[default]
    Euclidean,
    /// Pearson correlation distance $1 - r \in [0, 2]$.
    Correlation,
    /// Cosine distance $1 - \cos(\theta) \in [0, 2]$.
    Cosine,
    /// $L_1$ Manhattan / city-block distance.
    Manhattan,
}

impl DistanceMetric {
    /// Parse a distance metric from a case-insensitive name or alias.
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "euclidean" | "l2" | "euclid" => Ok(Self::Euclidean),
            "correlation" | "pearson" | "corr" => Ok(Self::Correlation),
            "cosine" | "cos" => Ok(Self::Cosine),
            "manhattan" | "cityblock" | "l1" => Ok(Self::Manhattan),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid distance metric {other:?}; expected 'euclidean', 'correlation', 'cosine', or 'manhattan'"
            ))),
        }
    }
}

/// Agglomerative linkage criterion (Lance-Williams recurrence family).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum LinkageMethod {
    /// Ward's minimum-variance criterion (SciPy-compatible $\sqrt{2\,\Delta\mathrm{ESS}}$ height).
    #[default]
    Ward,
    /// Unweighted Pair Group Method with Arithmetic Mean (UPGMA / average linkage).
    Average,
    /// Complete / farthest-neighbor linkage.
    Complete,
    /// Single / nearest-neighbor linkage.
    Single,
}

impl LinkageMethod {
    /// Parse a linkage method from a case-insensitive name or alias.
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ward" | "ward.d2" => Ok(Self::Ward),
            "average" | "upgma" | "avg" => Ok(Self::Average),
            "complete" | "max" | "farthest" => Ok(Self::Complete),
            "single" | "min" | "nearest" => Ok(Self::Single),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid linkage method {other:?}; expected 'ward', 'average', 'complete', or 'single'"
            ))),
        }
    }
}

/// Orientation of a dendrogram axes relative to an adjacent heatmap or plot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum DendrogramOrientation {
    /// Leaves at bottom (`y = 0`) pointing down toward the heatmap; root at top.
    #[default]
    Top,
    /// Leaves at top (`y = 0`) pointing up toward the heatmap; root at bottom.
    Bottom,
    /// Leaves at right (`x = 0`) pointing right toward the heatmap; root at left.
    Left,
    /// Leaves at left (`x = 0`) pointing left toward the heatmap; root at right.
    Right,
}

impl DendrogramOrientation {
    /// Parse a dendrogram orientation from a case-insensitive name.
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "top" | "up" => Ok(Self::Top),
            "bottom" | "down" => Ok(Self::Bottom),
            "left" => Ok(Self::Left),
            "right" => Ok(Self::Right),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid dendrogram orientation {other:?}; expected 'top', 'bottom', 'left', or 'right'"
            ))),
        }
    }
}

/// A single agglomerative merge step in SciPy / Mullner linkage format.
///
/// Original leaves carry indices `0..n_rows`; merge step `k` (`0..n_rows - 1`)
/// creates internal cluster index `n_rows + k` joining `left` and `right` at
/// height `distance` with `count` total descendant leaves.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LinkageNode {
    pub left: usize,
    pub right: usize,
    pub distance: f64,
    pub count: usize,
}

/// Complete dendrogram geometry and deterministic leaf ordering.
///
/// Each element `(xs, ys)` in [`Self::segments`] encodes a 3-segment U-shape
/// polyline `(x_left, y_left) -> (x_left, h) -> (x_right, h) -> (x_right, y_right)`
/// in canonical top-oriented coordinates where leaves occupy `0.0, 1.0, ..., n - 1.0`
/// along the leaf axis and `0.0` along the height axis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DendrogramLayout {
    pub leaf_order: Vec<usize>,
    pub segments: Vec<([f64; 4], [f64; 4])>,
    pub max_height: f64,
}

/// Finite upper cap for overflowed dissimilarities and merge heights.
///
/// Chosen so `MAX_FINITE_DISTANCE * 1.05` remains comfortably finite when
/// computing dendrogram axis limits while preserving distance monotonicity
/// across extreme inputs.
const MAX_FINITE_DISTANCE: f64 = f64::MAX * 0.25;

/// Validate that the chosen linkage method is mathematically compatible with
/// the chosen distance metric.
fn validate_metric_method(metric: DistanceMetric, method: LinkageMethod) -> Result<(), CoreError> {
    if method == LinkageMethod::Ward && metric != DistanceMetric::Euclidean {
        return Err(CoreError::InvalidSpec(format!(
            "hierarchical_cluster: LinkageMethod::Ward requires DistanceMetric::Euclidean, got {metric:?}"
        )));
    }
    Ok(())
}

/// Sanitize a computed dissimilarity into `[0.0, MAX_FINITE_DISTANCE]`.
#[inline]
fn sanitize_distance(d: f64) -> f64 {
    if d.is_finite() {
        d.clamp(0.0, MAX_FINITE_DISTANCE)
    } else if d.is_infinite() && d.is_sign_positive() {
        MAX_FINITE_DISTANCE
    } else {
        0.0
    }
}

/// Iterator over mutually finite `(a, b)` coordinate pairs from `u` and `v`.
#[inline]
fn finite_pairs<'a>(u: &'a [f64], v: &'a [f64]) -> impl Iterator<Item = (f64, f64)> + 'a {
    u.iter()
        .copied()
        .zip(v.iter().copied())
        .filter(|&(a, b)| a.is_finite() && b.is_finite())
}

/// Scale-normalized Pearson correlation (`centered = true`) or cosine (`centered = false`)
/// dissimilarity in `[0, 2]`, immune to overflow at `1e308` and underflow at `1e-200`.
fn angular_distance(u: &[f64], v: &[f64], centered: bool) -> f64 {
    let (mut valid, mut scale_u, mut scale_v) = (0usize, 0.0_f64, 0.0_f64);
    for (a, b) in finite_pairs(u, v) {
        valid += 1;
        scale_u = scale_u.max(a.abs());
        scale_v = scale_v.max(b.abs());
    }
    if valid == 0 || (centered && valid == 1) {
        return 1.0;
    }
    let (mean_u, mean_v, norm_u, norm_v) = if centered {
        let (mut sum_u, mut sum_v) = (0.0_f64, 0.0_f64);
        for (a, b) in finite_pairs(u, v) {
            if scale_u > 0.0 {
                sum_u += a / scale_u;
            }
            if scale_v > 0.0 {
                sum_v += b / scale_v;
            }
        }
        let (mu, mv) = (sum_u / valid as f64, sum_v / valid as f64);
        let (mut dev_u, mut dev_v) = (0.0_f64, 0.0_f64);
        for (a, b) in finite_pairs(u, v) {
            if scale_u > 0.0 {
                dev_u = dev_u.max((a / scale_u - mu).abs());
            }
            if scale_v > 0.0 {
                dev_v = dev_v.max((b / scale_v - mv).abs());
            }
        }
        (mu, mv, dev_u, dev_v)
    } else {
        (0.0, 0.0, scale_u, scale_v)
    };
    if norm_u == 0.0 && norm_v == 0.0 {
        return 0.0;
    }
    if norm_u == 0.0 || norm_v == 0.0 {
        return 1.0;
    }
    let (mut dot, mut nu2, mut nv2) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (a, b) in finite_pairs(u, v) {
        let du = if centered {
            (a / scale_u - mean_u) / norm_u
        } else {
            a / norm_u
        };
        let dv = if centered {
            (b / scale_v - mean_v) / norm_v
        } else {
            b / norm_v
        };
        dot += du * dv;
        nu2 += du * du;
        nv2 += dv * dv;
    }
    let denom = nu2.sqrt() * nv2.sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        1.0
    } else {
        (1.0 - (dot / denom).clamp(-1.0, 1.0)).clamp(0.0, 2.0)
    }
}

/// Compute a NaN/Inf-safe pairwise dissimilarity between two equal-length rows.
///
/// Returns `None` for unbounded metrics (`Euclidean`, `Manhattan`) when two
/// rows share zero mutually finite coordinates so `pairwise_distances` can
/// impute them cleanly rather than collapsing them to `0.0`.
fn row_distance(u: &[f64], v: &[f64], metric: DistanceMetric) -> Option<f64> {
    let n_cols = u.len().min(v.len());
    if n_cols == 0 {
        return Some(0.0);
    }

    match metric {
        DistanceMetric::Euclidean => {
            let (mut valid, mut max_abs, mut overflow_diff) = (0usize, 0.0_f64, false);
            for (a, b) in finite_pairs(u, v) {
                valid += 1;
                let diff = a - b;
                if diff.is_finite() {
                    max_abs = max_abs.max(diff.abs());
                } else {
                    overflow_diff = true;
                    max_abs = max_abs.max((0.5 * a - 0.5 * b).abs());
                }
            }
            if valid == 0 {
                return None;
            }
            if max_abs == 0.0 {
                return Some(0.0);
            }
            let scaled_sq: f64 = finite_pairs(u, v)
                .map(|(a, b)| {
                    let s = if overflow_diff {
                        (a / max_abs) - (b / max_abs)
                    } else {
                        (a - b) / max_abs
                    };
                    s * s
                })
                .sum();
            Some(sanitize_distance(
                max_abs * (scaled_sq * (n_cols as f64 / valid as f64)).sqrt(),
            ))
        }
        DistanceMetric::Manhattan => {
            let (mut valid, mut sum_abs) = (0usize, 0.0_f64);
            for (a, b) in finite_pairs(u, v) {
                let diff = (a - b).abs();
                sum_abs = if diff.is_finite() {
                    sum_abs + diff
                } else {
                    f64::INFINITY
                };
                valid += 1;
            }
            if valid == 0 {
                return None;
            }
            Some(sanitize_distance(sum_abs * (n_cols as f64 / valid as f64)))
        }
        DistanceMetric::Correlation => Some(angular_distance(u, v, true)),
        DistanceMetric::Cosine => Some(angular_distance(u, v, false)),
    }
}

/// Validate matrix shape and compute the symmetric `n_rows x n_rows` pairwise
/// dissimilarity matrix in row-major order.
pub fn pairwise_distances(
    data: &[f64],
    n_rows: usize,
    n_cols: usize,
    metric: DistanceMetric,
) -> Result<Vec<f64>, CoreError> {
    let expected = n_rows.checked_mul(n_cols).ok_or_else(|| {
        CoreError::InvalidSpec(format!(
            "hierarchical_cluster: dimensions ({n_rows} x {n_cols}) overflow usize"
        ))
    })?;
    if data.len() != expected {
        return Err(CoreError::DataLengthMismatch(format!(
            "hierarchical_cluster: data length {} does not match n_rows * n_cols ({n_rows} * {n_cols} = {expected})",
            data.len()
        )));
    }
    let mat_len = n_rows.checked_mul(n_rows).ok_or_else(|| {
        CoreError::InvalidSpec(format!(
            "hierarchical_cluster: pairwise distance matrix ({n_rows} x {n_rows}) overflows usize"
        ))
    })?;

    let mut dist = vec![0.0_f64; mat_len];
    if n_rows <= 1 || n_cols == 0 {
        return Ok(dist);
    }

    let mut missing_pairs: Vec<(usize, usize)> = Vec::new();
    let mut max_finite_dist = 0.0_f64;
    let mut has_finite_pair = false;

    for i in 0..n_rows {
        let row_i = &data[i * n_cols..(i + 1) * n_cols];
        for j in (i + 1)..n_rows {
            let row_j = &data[j * n_cols..(j + 1) * n_cols];
            match row_distance(row_i, row_j, metric) {
                Some(raw_d) => {
                    let d = sanitize_distance(raw_d);
                    max_finite_dist = max_finite_dist.max(d);
                    has_finite_pair = true;
                    dist[i * n_rows + j] = d;
                    dist[j * n_rows + i] = d;
                }
                None => missing_pairs.push((i, j)),
            }
        }
    }

    if !missing_pairs.is_empty() {
        let impute = if has_finite_pair {
            max_finite_dist
        } else {
            0.0
        };
        for (i, j) in missing_pairs {
            dist[i * n_rows + j] = impute;
            dist[j * n_rows + i] = impute;
        }
    }

    Ok(dist)
}

/// Lance-Williams dissimilarity update for merging clusters `A` and `B` relative
/// to cluster `C`.
///
/// All four supported methods (`Ward`, `Average`, `Complete`, `Single`) are
/// reducible; clamping against tiny IEEE-754 undershoot guarantees strict
/// reducibility in floating point.
#[inline]
fn lance_williams(
    method: LinkageMethod,
    d_ac: f64,
    d_bc: f64,
    d_ab: f64,
    na: usize,
    nb: usize,
    nc: usize,
) -> f64 {
    match method {
        LinkageMethod::Single => d_ac.min(d_bc),
        LinkageMethod::Complete => d_ac.max(d_bc),
        LinkageMethod::Average => {
            let na_f = na as f64;
            let nb_f = nb as f64;
            let denom = na_f + nb_f;
            let raw = (na_f / denom) * d_ac + (nb_f / denom) * d_bc;
            let lo = d_ac.min(d_bc);
            let hi = d_ac.max(d_bc);
            if raw.is_finite() {
                raw.clamp(lo, hi)
            } else {
                hi.min(MAX_FINITE_DISTANCE)
            }
        }
        LinkageMethod::Ward => {
            let na_f = na as f64;
            let nb_f = nb as f64;
            let nc_f = nc as f64;
            let total = na_f + nb_f + nc_f;
            let max_d = d_ac.max(d_bc).max(d_ab);
            let raw = if max_d <= 0.0 || !max_d.is_finite() {
                sanitize_distance(max_d)
            } else {
                // Always scale by max_d with normalized weights so neither small
                // distances (< ~1e-154) underflow nor extreme distances overflow.
                let (sac, sbc, sab) = (d_ac / max_d, d_bc / max_d, d_ab / max_d);
                let quad = (((na_f + nc_f) * sac * sac + (nb_f + nc_f) * sbc * sbc
                    - nc_f * sab * sab)
                    / total)
                    .max(0.0);
                sanitize_distance(max_d * quad.sqrt())
            };
            let min_d = d_ac.min(d_bc).min(MAX_FINITE_DISTANCE);
            if d_ab <= min_d { raw.max(min_d) } else { raw }
        }
    }
}

/// Union-Find find with iterative path halving.
#[inline]
fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Run $O(n^2)$ Nearest-Neighbor Chain Lance-Williams agglomerative clustering
/// on a precomputed symmetric `n x n` distance matrix.
fn nn_chain_linkage(orig_dist: &[f64], n: usize, method: LinkageMethod) -> Vec<LinkageNode> {
    if n <= 1 {
        return Vec::new();
    }

    let mut dist = orig_dist.to_vec();
    let mut active: Vec<usize> = (0..n).collect();
    let mut size: Vec<usize> = vec![1; n];
    let mut slot_height: Vec<f64> = vec![0.0; n];
    let mut chain: Vec<usize> = Vec::with_capacity(n);
    let mut raw_merges: Vec<(usize, usize, f64)> = Vec::with_capacity(n - 1);

    while active.len() > 1 {
        if chain.is_empty() {
            if let Some(&first) = active.iter().min() {
                chain.push(first);
            } else {
                break;
            }
        }

        let x = chain[chain.len() - 1];
        let pred = (chain.len() >= 2).then(|| chain[chain.len() - 2]);

        let (mut best_y, mut best_d) = (usize::MAX, f64::INFINITY);
        for &cand in &active {
            if cand == x {
                continue;
            }
            let d = dist[x * n + cand];
            let is_better = d < best_d
                || (d == best_d && (Some(cand) == pred || (Some(best_y) != pred && cand < best_y)));
            if is_better {
                best_d = d;
                best_y = cand;
            }
        }

        if best_y == usize::MAX {
            break;
        }

        if Some(best_y) == pred {
            chain.truncate(chain.len() - 2);

            let (a, b) = if x < best_y { (x, best_y) } else { (best_y, x) };
            let d_ab = sanitize_distance(best_d);
            let merge_h = d_ab.max(slot_height[a]).max(slot_height[b]);
            raw_merges.push((a, b, merge_h));

            let (na, nb) = (size[a], size[b]);
            if let Some(pos) = active.iter().position(|&v| v == b) {
                active.swap_remove(pos);
            }

            for &c in &active {
                if c == a {
                    continue;
                }
                let d_new = sanitize_distance(lance_williams(
                    method,
                    dist[a * n + c],
                    dist[b * n + c],
                    d_ab,
                    na,
                    nb,
                    size[c],
                ));
                dist[a * n + c] = d_new;
                dist[c * n + a] = d_new;
            }

            size[a] = na + nb;
            slot_height[a] = merge_h;
        } else {
            chain.push(best_y);
        }
    }

    // Stable sort by merge height preserves parent-after-child topological order
    // whenever equal-height merges occur.
    raw_merges.sort_by(|a, b| a.2.total_cmp(&b.2));

    // Relabel raw leaf-slot merges into canonical linkage nodes `n .. 2n - 1`.
    let total_nodes = 2 * n - 1;
    let mut uf_parent: Vec<usize> = (0..n).collect();
    let mut uf_rank: Vec<u8> = vec![0; n];
    let mut cluster_id: Vec<usize> = (0..n).collect();
    let mut cluster_size: Vec<usize> = vec![1; total_nodes];
    let mut nodes: Vec<LinkageNode> = Vec::with_capacity(n - 1);

    for (step, &(a, b, height)) in raw_merges.iter().enumerate() {
        let ra = uf_find(&mut uf_parent, a);
        let rb = uf_find(&mut uf_parent, b);
        if ra == rb {
            continue;
        }
        let mut left = cluster_id[ra];
        let mut right = cluster_id[rb];
        if left > right {
            std::mem::swap(&mut left, &mut right);
        }
        let new_id = n + step;
        let new_count = cluster_size[left] + cluster_size[right];
        cluster_size[new_id] = new_count;

        nodes.push(LinkageNode {
            left,
            right,
            distance: height.max(0.0),
            count: new_count,
        });

        let new_root = if uf_rank[ra] < uf_rank[rb] {
            uf_parent[ra] = rb;
            rb
        } else {
            uf_parent[rb] = ra;
            if uf_rank[ra] == uf_rank[rb] {
                uf_rank[ra] = uf_rank[ra].saturating_add(1);
            }
            ra
        };
        cluster_id[new_root] = new_id;
    }

    nodes
}

/// Compute the SciPy-compatible linkage tree for `data` (`n_rows x n_cols`, row-major).
pub fn compute_linkage(
    data: &[f64],
    n_rows: usize,
    n_cols: usize,
    metric: DistanceMetric,
    method: LinkageMethod,
) -> Result<Vec<LinkageNode>, CoreError> {
    validate_metric_method(metric, method)?;
    let dist = pairwise_distances(data, n_rows, n_cols, metric)?;
    Ok(nn_chain_linkage(&dist, n_rows, method))
}

/// Build deterministic leaf order (canonical subtree-size ordering refined by
/// bottom-up optimal adjacent-pair subtree flipping) and U-shaped dendrogram
/// polyline segments from a linkage tree and pairwise distance matrix.
fn layout_from_linkage(nodes: &[LinkageNode], orig_dist: &[f64], n: usize) -> DendrogramLayout {
    if n == 0 {
        return DendrogramLayout {
            leaf_order: Vec::new(),
            segments: Vec::new(),
            max_height: 0.0,
        };
    }
    if n == 1 || nodes.is_empty() {
        return DendrogramLayout {
            leaf_order: (0..n).collect(),
            segments: Vec::new(),
            max_height: 0.0,
        };
    }

    let total_nodes = n + nodes.len();
    let mut children: Vec<(usize, usize)> = vec![(0, 0); nodes.len()];
    let mut node_count: Vec<usize> = vec![1; total_nodes];
    let mut node_height: Vec<f64> = vec![0.0; total_nodes];
    let mut min_leaf: Vec<usize> = (0..total_nodes).collect();
    let mut first_leaf: Vec<usize> = (0..total_nodes).collect();
    let mut last_leaf: Vec<usize> = (0..total_nodes).collect();
    let mut flip_flag: Vec<bool> = vec![false; total_nodes];

    // 1. Canonical subtree-size ordering + bottom-up adjacent-pair flip optimization.
    for (step, node) in nodes.iter().enumerate() {
        let u = n + step;
        let (mut l, mut r) = (node.left, node.right);

        // Deterministic canonical order: smaller subtree on the left; tie-break
        // by lower merge height, then smaller minimum leaf index.
        if (node_count[r], node_height[r].to_bits(), min_leaf[r])
            < (node_count[l], node_height[l].to_bits(), min_leaf[l])
        {
            std::mem::swap(&mut l, &mut r);
        }

        // Optimal adjacent-pair subtree flipping across the (l, r) boundary.
        let (mut best_fl, mut best_fr) = (false, false);
        let mut best_boundary = orig_dist[last_leaf[l] * n + first_leaf[r]];
        let fl_opts: &[bool] = if l >= n { &[false, true] } else { &[false] };
        let fr_opts: &[bool] = if r >= n { &[false, true] } else { &[false] };

        for &fl in fl_opts {
            let end_l = if fl { first_leaf[l] } else { last_leaf[l] };
            for &fr in fr_opts {
                let start_r = if fr { last_leaf[r] } else { first_leaf[r] };
                let d = orig_dist[end_l * n + start_r];
                if d < best_boundary {
                    best_boundary = d;
                    best_fl = fl;
                    best_fr = fr;
                }
            }
        }

        if best_fl {
            flip_flag[l] = !flip_flag[l];
            std::mem::swap(&mut first_leaf[l], &mut last_leaf[l]);
        }
        if best_fr {
            flip_flag[r] = !flip_flag[r];
            std::mem::swap(&mut first_leaf[r], &mut last_leaf[r]);
        }

        children[step] = (l, r);
        node_count[u] = node.count;
        node_height[u] = node
            .distance
            .max(node_height[l])
            .max(node_height[r])
            .max(0.0);
        min_leaf[u] = min_leaf[l].min(min_leaf[r]);
        first_leaf[u] = first_leaf[l];
        last_leaf[u] = last_leaf[r];
    }

    // 2. Iterative top-down traversal pushing lazy flip flags down to produce
    //    both the exact leaf permutation and final child ordering.
    let root = n + nodes.len() - 1;
    let mut final_children = children;
    let mut leaf_order = Vec::with_capacity(n);
    let mut stack: Vec<(usize, bool)> = Vec::with_capacity(n * 2);
    stack.push((root, false));

    while let Some((node_id, parent_flipped)) = stack.pop() {
        if node_id < n {
            leaf_order.push(node_id);
        } else {
            let step = node_id - n;
            let eff_flip = parent_flipped ^ flip_flag[node_id];
            let (mut l, mut r) = final_children[step];
            if eff_flip {
                std::mem::swap(&mut l, &mut r);
            }
            final_children[step] = (l, r);
            // Push right first so left is visited first (in-order left-to-right).
            stack.push((r, eff_flip));
            stack.push((l, eff_flip));
        }
    }

    // 3. Assign exact leaf coordinates `0.0 .. (n - 1) as f64` and build U-segments.
    let mut node_x: Vec<f64> = vec![0.0; total_nodes];
    let mut node_y: Vec<f64> = vec![0.0; total_nodes];
    for (pos, &leaf_id) in leaf_order.iter().enumerate() {
        node_x[leaf_id] = pos as f64;
        node_y[leaf_id] = 0.0;
    }

    let mut segments: Vec<([f64; 4], [f64; 4])> = Vec::with_capacity(nodes.len());
    let mut max_height = 0.0_f64;

    for (step, &(l, r)) in final_children.iter().enumerate() {
        let u = n + step;
        let x_left = node_x[l];
        let y_left = node_y[l];
        let x_right = node_x[r];
        let y_right = node_y[r];
        let h = node_height[u].max(y_left).max(y_right);

        segments.push(([x_left, x_left, x_right, x_right], [y_left, h, h, y_right]));
        node_x[u] = 0.5 * (x_left + x_right);
        node_y[u] = h;
        if h > max_height {
            max_height = h;
        }
    }

    DendrogramLayout {
        leaf_order,
        segments,
        max_height,
    }
}

/// Perform hierarchical agglomerative clustering on a row-major `n_rows x n_cols`
/// matrix and compute its dendrogram U-segment layout.
///
/// - Handles `NaN` and `±Inf` values gracefully via pairwise-complete distance
///   evaluation.
/// - Handles empty (`n_rows == 0`), singleton (`n_rows == 1`), and zero-column
///   (`n_cols == 0`) inputs without panicking.
/// - Uses $O(n^2)$ Nearest-Neighbor Chain Lance-Williams clustering with
///   deterministic subtree-size + optimal adjacent-pair leaf ordering.
pub fn hierarchical_cluster(
    data: &[f64],
    n_rows: usize,
    n_cols: usize,
    metric: DistanceMetric,
    method: LinkageMethod,
) -> Result<DendrogramLayout, CoreError> {
    validate_metric_method(metric, method)?;
    let orig_dist = pairwise_distances(data, n_rows, n_cols, metric)?;
    let nodes = nn_chain_linkage(&orig_dist, n_rows, method);
    Ok(layout_from_linkage(&nodes, &orig_dist, n_rows))
}

/// Emit a dendrogram into `ax` as standard [`crate::spec::SeriesSpec::Line`] polylines with
/// hidden spines/ticks and exact leaf-axis alignment to heatmap cells `0..n_leaves`.
///
/// Coordinate conventions:
/// - Leaf centers sit at `0.0, 1.0, ..., (n_leaves - 1) as f64`, and the leaf
///   axis spans `(-0.5, n_leaves as f64 - 0.5)` with zero margins, matching
///   Plotato's `heatmap()` extent `[-0.5, n - 0.5]`.
/// - `Top`: leaves at `y = 0`, root at `y = +max_height`.
/// - `Bottom`: leaves at `y = 0`, root at `y = -max_height`.
/// - `Left`: leaves at `x = 0`, root at `x = -max_height`, with `invert_y = true`
///   so leaf 0 aligns with the top row of `heatmap()` (`origin_lower = false`).
/// - `Right`: leaves at `x = 0`, root at `x = +max_height`, with `invert_y = true`
///   so leaf 0 aligns with the top row of `heatmap()` (`origin_lower = false`).
pub fn apply_dendrogram(
    ax: &mut AxesSpec,
    layout: &DendrogramLayout,
    orientation: DendrogramOrientation,
    color: Option<Color>,
    linewidth: f64,
    theme: &Theme,
) {
    let col = color.unwrap_or(theme.axes_edgecolor);
    let lw = bio_clean_pos(linewidth, theme.axes_linewidth.max(0.8));

    let n_leaves = layout.leaf_order.len();
    let leaf_lim = if n_leaves > 0 {
        (-0.5, (n_leaves as f64) - 0.5)
    } else {
        (-0.5, 0.5)
    };
    let h_span = bio_clean_pos(layout.max_height, 1.0);
    let padded_h = h_span * 1.05;
    let h_outer = if padded_h.is_finite() {
        padded_h
    } else {
        h_span
    };

    // Clean frameless dendrogram axes aligned flush with adjacent heatmap.
    ax.config.spines = Some(bio_no_spines());
    ax.config.xticks = Some(Vec::new());
    ax.config.yticks = Some(Vec::new());
    ax.config.xticklabels = Some(Vec::new());
    ax.config.yticklabels = Some(Vec::new());
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);
    ax.config.minor_ticks_x = Some(false);
    ax.config.minor_ticks_y = Some(false);
    ax.config.margin_x = Some(0.0);
    ax.config.margin_y = Some(0.0);

    let (xlim, ylim, invert_y) = match orientation {
        DendrogramOrientation::Top => (leaf_lim, (0.0, h_outer), false),
        DendrogramOrientation::Bottom => (leaf_lim, (-h_outer, 0.0), false),
        DendrogramOrientation::Left => ((-h_outer, 0.0), leaf_lim, true),
        DendrogramOrientation::Right => ((0.0, h_outer), leaf_lim, true),
    };
    ax.config.xlim = Some(xlim);
    ax.config.ylim = Some(ylim);
    ax.config.invert_y = invert_y;

    for &(seg_x, seg_y) in &layout.segments {
        if !seg_x.iter().all(|v| v.is_finite()) || !seg_y.iter().all(|v| v.is_finite()) {
            continue;
        }
        let (x, y) = match orientation {
            DendrogramOrientation::Top => (seg_x.to_vec(), seg_y.to_vec()),
            DendrogramOrientation::Bottom => (seg_x.to_vec(), seg_y.map(|v| -v).to_vec()),
            DendrogramOrientation::Left => (seg_y.map(|v| -v).to_vec(), seg_x.to_vec()),
            DendrogramOrientation::Right => (seg_y.to_vec(), seg_x.to_vec()),
        };
        bio_push_line(
            ax,
            x,
            y,
            col,
            lw,
            LineStyle::Solid,
            1.0,
            None,
            StepMode::None,
            2,
        );
    }
}

/// Reorder a row-major `n_rows x n_cols` matrix according to `row_order` and
/// `col_order`, producing a row-major `row_order.len() x col_order.len()` vector.
///
/// Out-of-bounds indices or truncated `data` entries safely yield `f64::NAN`
/// instead of panicking.
pub fn reorder_matrix(
    data: &[f64],
    n_rows: usize,
    n_cols: usize,
    row_order: &[usize],
    col_order: &[usize],
) -> Vec<f64> {
    if row_order.is_empty() || col_order.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(row_order.len().saturating_mul(col_order.len()));
    for &r in row_order {
        let row_base = (r < n_rows).then(|| r.checked_mul(n_cols)).flatten();
        for &c in col_order {
            let val = (c < n_cols)
                .then(|| row_base.and_then(|b| data.get(b.checked_add(c)?).copied()))
                .flatten()
                .unwrap_or(f64::NAN);
            out.push(val);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{GridCell, SeriesSpec};
    use plotato_style::SpineVisibility;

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

    fn is_bijection(perm: &[usize], n: usize) -> bool {
        if perm.len() != n {
            return false;
        }
        let mut seen = vec![false; n];
        for &v in perm {
            if v >= n || seen[v] {
                return false;
            }
            seen[v] = true;
        }
        true
    }

    /// Two well-separated clusters interleaved in input row order:
    /// even rows (0, 2, 4, 6) near (0, 0, 0), odd rows (1, 3, 5, 7) near (10, 10, 10).
    fn two_cluster_data() -> (Vec<f64>, usize, usize) {
        let rows: [[f64; 3]; 8] = [
            [0.0, 0.1, -0.1],  // 0 -> A
            [10.0, 10.2, 9.9], // 1 -> B
            [0.2, -0.1, 0.1],  // 2 -> A
            [9.8, 10.1, 10.3], // 3 -> B
            [-0.1, 0.2, 0.0],  // 4 -> A
            [10.3, 9.8, 10.0], // 5 -> B
            [0.1, 0.0, 0.2],   // 6 -> A
            [9.9, 10.0, 9.8],  // 7 -> B
        ];
        let flat: Vec<f64> = rows.iter().flatten().copied().collect();
        (flat, 8, 3)
    }

    #[test]
    fn ward_and_average_separate_two_synthetic_clusters() {
        let (data, n_rows, n_cols) = two_cluster_data();

        for method in [
            LinkageMethod::Ward,
            LinkageMethod::Average,
            LinkageMethod::Complete,
            LinkageMethod::Single,
        ] {
            let layout =
                hierarchical_cluster(&data, n_rows, n_cols, DistanceMetric::Euclidean, method)
                    .expect("clustering should succeed");

            assert!(
                is_bijection(&layout.leaf_order, n_rows),
                "leaf_order must be a bijection for {method:?}: {:?}",
                layout.leaf_order
            );
            assert_eq!(layout.segments.len(), n_rows - 1);
            assert!(layout.max_height > 5.0);

            // First 4 leaves must all belong to one cluster (same parity),
            // and last 4 leaves must all belong to the other cluster.
            let first_parity = layout.leaf_order[0] % 2;
            for &idx in &layout.leaf_order[..4] {
                assert_eq!(
                    idx % 2,
                    first_parity,
                    "{method:?} failed to separate cluster 1: {:?}",
                    layout.leaf_order
                );
            }
            for &idx in &layout.leaf_order[4..] {
                assert_eq!(
                    idx % 2,
                    1 - first_parity,
                    "{method:?} failed to separate cluster 2: {:?}",
                    layout.leaf_order
                );
            }

            // Final (root) merge height must exceed all intra-cluster merges by a wide margin.
            let root_h = layout.segments[layout.segments.len() - 1].1[1];
            let max_intra_h = layout.segments[..layout.segments.len() - 1]
                .iter()
                .map(|s| s.1[1])
                .fold(0.0_f64, f64::max);
            assert!(
                root_h > max_intra_h * 5.0,
                "{method:?}: root_h={root_h} should dominate max_intra_h={max_intra_h}"
            );
        }
    }

    #[test]
    fn leaf_order_is_bijection_across_all_metrics_methods_and_sizes() {
        let metrics = [
            DistanceMetric::Euclidean,
            DistanceMetric::Correlation,
            DistanceMetric::Cosine,
            DistanceMetric::Manhattan,
        ];
        let methods = [
            LinkageMethod::Ward,
            LinkageMethod::Average,
            LinkageMethod::Complete,
            LinkageMethod::Single,
        ];

        for n in [0usize, 1, 2, 3, 7, 25] {
            let n_cols = 4;
            let mut data = Vec::with_capacity(n * n_cols);
            for i in 0..n {
                for j in 0..n_cols {
                    let v = ((i * 7 + j * 13) % 19) as f64 * 0.35 - 2.0 + (i as f64) * 0.1;
                    data.push(v);
                }
            }
            for metric in metrics {
                for method in methods {
                    if method == LinkageMethod::Ward && metric != DistanceMetric::Euclidean {
                        assert!(matches!(
                            hierarchical_cluster(&data, n, n_cols, metric, method),
                            Err(CoreError::InvalidSpec(_))
                        ));
                        continue;
                    }
                    let layout = hierarchical_cluster(&data, n, n_cols, metric, method)
                        .expect("clustering should succeed");
                    assert!(
                        is_bijection(&layout.leaf_order, n),
                        "not a bijection for n={n}, {metric:?}, {method:?}: {:?}",
                        layout.leaf_order
                    );
                    assert_eq!(layout.segments.len(), n.saturating_sub(1));
                    assert!(layout.max_height.is_finite() && layout.max_height >= 0.0);
                    for (xs, ys) in &layout.segments {
                        assert!(xs.iter().all(|v| v.is_finite()));
                        assert!(ys.iter().all(|v| v.is_finite() && *v >= 0.0));
                        // U-shape invariants: vertical legs and flat top bar.
                        assert_eq!(xs[0], xs[1]);
                        assert_eq!(xs[2], xs[3]);
                        assert_eq!(ys[1], ys[2]);
                        assert!(ys[1] >= ys[0]);
                        assert!(ys[1] >= ys[3]);
                    }
                }
            }
        }
    }

    #[test]
    fn exact_ward_and_average_heights_match_analytical_values() {
        // 1D points: 0.0, 2.0, 4.0, 10.0
        let data = [0.0, 2.0, 4.0, 10.0];

        // Ward:
        // Merge {0, 2} -> d = 2.0 (centroid 1, size 2)
        // Merge {0,2} with {4} -> sqrt(2 * 2 * 1 / 3) * |1 - 4| = sqrt(12)
        // Merge {0,2,4} (centroid 2, size 3) with {10} -> sqrt(2 * 3 * 1 / 4) * |2 - 10| = sqrt(96)
        let ward =
            compute_linkage(&data, 4, 1, DistanceMetric::Euclidean, LinkageMethod::Ward).unwrap();
        assert_eq!(ward.len(), 3);
        assert!((ward[0].distance - 2.0).abs() < 1e-12);
        assert!((ward[1].distance - 12.0_f64.sqrt()).abs() < 1e-12);
        assert!((ward[2].distance - 96.0_f64.sqrt()).abs() < 1e-12);
        assert_eq!(ward[2].count, 4);

        // Average (UPGMA):
        // Merge {0, 2} -> d = 2.0
        // d({0,2}, {4}) = (4 + 2) / 2 = 3.0
        // d({0,2,4}, {10}) = (10 + 8 + 6) / 3 = 8.0
        let avg = compute_linkage(
            &data,
            4,
            1,
            DistanceMetric::Euclidean,
            LinkageMethod::Average,
        )
        .unwrap();
        assert_eq!(avg.len(), 3);
        assert!((avg[0].distance - 2.0).abs() < 1e-12);
        assert!((avg[1].distance - 3.0).abs() < 1e-12);
        assert!((avg[2].distance - 8.0).abs() < 1e-12);
    }

    #[test]
    fn nan_inf_and_edge_inputs_never_panic() {
        // Matrix containing NaNs, +Inf, -Inf, and an all-NaN row.
        let data = vec![
            1.0,
            f64::NAN,
            3.0,
            1.1,
            2.0,
            3.2,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            5.0,
            5.0,
            5.0,
        ];
        for metric in [
            DistanceMetric::Euclidean,
            DistanceMetric::Correlation,
            DistanceMetric::Cosine,
            DistanceMetric::Manhattan,
        ] {
            for method in [
                LinkageMethod::Ward,
                LinkageMethod::Average,
                LinkageMethod::Complete,
                LinkageMethod::Single,
            ] {
                if method == LinkageMethod::Ward && metric != DistanceMetric::Euclidean {
                    assert!(matches!(
                        hierarchical_cluster(&data, 4, 3, metric, method),
                        Err(CoreError::InvalidSpec(_))
                    ));
                    continue;
                }
                let layout = hierarchical_cluster(&data, 4, 3, metric, method).unwrap();
                assert!(is_bijection(&layout.leaf_order, 4));
                assert_eq!(layout.segments.len(), 3);
                assert!(layout.max_height.is_finite());
            }
        }

        // Zero columns with multiple rows -> all zero distances, valid bijection.
        let zero_col =
            hierarchical_cluster(&[], 4, 0, DistanceMetric::Euclidean, LinkageMethod::Ward)
                .unwrap();
        assert!(is_bijection(&zero_col.leaf_order, 4));
        assert_eq!(zero_col.max_height, 0.0);

        // Mismatched length returns CoreError::DataLengthMismatch.
        let err = hierarchical_cluster(
            &[1.0, 2.0, 3.0],
            2,
            2,
            DistanceMetric::Euclidean,
            LinkageMethod::Ward,
        );
        assert!(matches!(err, Err(CoreError::DataLengthMismatch(_))));
    }

    #[test]
    fn all_four_dendrogram_orientations_emit_valid_aligned_segments() {
        let (data, n_rows, n_cols) = two_cluster_data();
        let layout = hierarchical_cluster(
            &data,
            n_rows,
            n_cols,
            DistanceMetric::Euclidean,
            LinkageMethod::Ward,
        )
        .unwrap();
        let theme = Theme::ultraplot();
        let h_outer = layout.max_height * 1.05;
        let expected_leaf_lim = (-0.5, n_rows as f64 - 0.5);
        let hidden_spines = SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        };

        for orientation in [
            DendrogramOrientation::Top,
            DendrogramOrientation::Bottom,
            DendrogramOrientation::Left,
            DendrogramOrientation::Right,
        ] {
            let mut ax = test_axes();
            apply_dendrogram(&mut ax, &layout, orientation, None, 1.2, &theme);

            assert_eq!(ax.config.spines, Some(hidden_spines));
            assert_eq!(ax.config.xticks, Some(Vec::new()));
            assert_eq!(ax.config.yticks, Some(Vec::new()));
            assert_eq!(ax.config.grid_x, Some(false));
            assert_eq!(ax.config.grid_y, Some(false));
            assert_eq!(ax.config.margin_x, Some(0.0));
            assert_eq!(ax.config.margin_y, Some(0.0));
            assert_eq!(ax.series.len(), layout.segments.len());

            match orientation {
                DendrogramOrientation::Top => {
                    assert_eq!(ax.config.xlim, Some(expected_leaf_lim));
                    assert_eq!(ax.config.ylim, Some((0.0, h_outer)));
                    assert!(!ax.config.invert_y);
                }
                DendrogramOrientation::Bottom => {
                    assert_eq!(ax.config.xlim, Some(expected_leaf_lim));
                    assert_eq!(ax.config.ylim, Some((-h_outer, 0.0)));
                    assert!(!ax.config.invert_y);
                }
                DendrogramOrientation::Left => {
                    assert_eq!(ax.config.xlim, Some((-h_outer, 0.0)));
                    assert_eq!(ax.config.ylim, Some(expected_leaf_lim));
                    assert!(ax.config.invert_y);
                }
                DendrogramOrientation::Right => {
                    assert_eq!(ax.config.xlim, Some((0.0, h_outer)));
                    assert_eq!(ax.config.ylim, Some(expected_leaf_lim));
                    assert!(ax.config.invert_y);
                }
            }

            let (x_lo, x_hi) = ax.config.xlim.unwrap();
            let (y_lo, y_hi) = ax.config.ylim.unwrap();
            for s in &ax.series {
                match s {
                    SeriesSpec::Line {
                        x, y, linewidth, ..
                    } => {
                        assert_eq!(x.len(), 4);
                        assert_eq!(y.len(), 4);
                        assert!((*linewidth - 1.2).abs() < 1e-12);
                        for (&xv, &yv) in x.iter().zip(y.iter()) {
                            assert!(xv.is_finite() && yv.is_finite());
                            assert!(
                                xv >= x_lo - 1e-9 && xv <= x_hi + 1e-9,
                                "{orientation:?}: x={xv} outside [{x_lo}, {x_hi}]"
                            );
                            assert!(
                                yv >= y_lo - 1e-9 && yv <= y_hi + 1e-9,
                                "{orientation:?}: y={yv} outside [{y_lo}, {y_hi}]"
                            );
                        }
                    }
                    other => panic!("expected SeriesSpec::Line, got {other:?}"),
                }
            }
        }
    }

    #[test]
    fn reorder_matrix_permutes_rows_and_cols_safely() {
        // 3x2 matrix:
        // row 0: [10, 11]
        // row 1: [20, 21]
        // row 2: [30, 31]
        let data = [10.0, 11.0, 20.0, 21.0, 30.0, 31.0];
        let reordered = reorder_matrix(&data, 3, 2, &[2, 0, 1], &[1, 0]);
        assert_eq!(reordered, vec![31.0, 30.0, 11.0, 10.0, 21.0, 20.0]);

        // Empty orders yield empty output without panicking.
        assert!(reorder_matrix(&data, 3, 2, &[], &[0, 1]).is_empty());
        assert!(reorder_matrix(&data, 3, 2, &[0], &[]).is_empty());

        // Out-of-bounds indices yield NaN instead of panicking.
        let oob = reorder_matrix(&data, 3, 2, &[0, 99], &[0, 5]);
        assert_eq!(oob.len(), 4);
        assert_eq!(oob[0], 10.0);
        assert!(oob[1].is_nan());
        assert!(oob[2].is_nan());
        assert!(oob[3].is_nan());
    }

    #[test]
    fn clustering_is_deterministic() {
        let (data, n_rows, n_cols) = two_cluster_data();
        let a = hierarchical_cluster(
            &data,
            n_rows,
            n_cols,
            DistanceMetric::Correlation,
            LinkageMethod::Average,
        )
        .unwrap();
        let b = hierarchical_cluster(
            &data,
            n_rows,
            n_cols,
            DistanceMetric::Correlation,
            LinkageMethod::Average,
        )
        .unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn correlation_and_cosine_metrics_identify_profile_similarity() {
        // Rows 0 and 2 have identical linear increasing shape (scaled/shifted);
        // Rows 1 and 3 have identical linear decreasing shape.
        let data = [
            1.0, 2.0, 3.0, 4.0, // 0: increasing
            4.0, 3.0, 2.0, 1.0, // 1: decreasing
            10.0, 20.0, 30.0, 40.0, // 2: increasing (10x)
            8.0, 6.0, 4.0, 2.0, // 3: decreasing (2x)
        ];
        for metric in [DistanceMetric::Correlation, DistanceMetric::Cosine] {
            let layout = hierarchical_cluster(&data, 4, 4, metric, LinkageMethod::Average).unwrap();
            assert!(is_bijection(&layout.leaf_order, 4));
            // {0, 2} and {1, 3} must be grouped adjacently.
            let first_pair = [layout.leaf_order[0], layout.leaf_order[1]];
            assert_eq!(first_pair[0] % 2, first_pair[1] % 2);
        }
    }

    #[test]
    fn adjacent_pair_flipping_minimizes_inter_cluster_boundary_jump() {
        // Two 2-point subclusters on 1D line:
        // Cluster A = {0: 0.0, 1: 3.0}, Cluster B = {2: 10.0, 3: 13.0}
        // Optimal boundary places 1 (3.0) adjacent to 2 (10.0), giving gap 7.0
        // instead of 0 (0.0) next to 2 (10.0) or 1 (3.0) next to 3 (13.0).
        let data = [0.0, 3.0, 10.0, 13.0];
        let layout = hierarchical_cluster(
            &data,
            4,
            1,
            DistanceMetric::Euclidean,
            LinkageMethod::Average,
        )
        .unwrap();
        assert!(is_bijection(&layout.leaf_order, 4));
        let boundary_gap = (data[layout.leaf_order[1]] - data[layout.leaf_order[2]]).abs();
        assert!(
            (boundary_gap - 7.0).abs() < 1e-12,
            "expected optimal boundary gap 7.0, got {boundary_gap} for order {:?}",
            layout.leaf_order
        );
    }

    #[test]
    fn enum_parsers_accept_canonical_names_and_reject_unknown() {
        assert_eq!(
            DistanceMetric::from_name("euclidean").unwrap(),
            DistanceMetric::Euclidean
        );
        assert_eq!(
            DistanceMetric::from_name("CORRELATION").unwrap(),
            DistanceMetric::Correlation
        );
        assert_eq!(
            DistanceMetric::from_name("cosine").unwrap(),
            DistanceMetric::Cosine
        );
        assert_eq!(
            DistanceMetric::from_name("manhattan").unwrap(),
            DistanceMetric::Manhattan
        );
        assert!(DistanceMetric::from_name("hamming").is_err());

        assert_eq!(
            LinkageMethod::from_name("ward").unwrap(),
            LinkageMethod::Ward
        );
        assert_eq!(
            LinkageMethod::from_name("average").unwrap(),
            LinkageMethod::Average
        );
        assert_eq!(
            LinkageMethod::from_name("complete").unwrap(),
            LinkageMethod::Complete
        );
        assert_eq!(
            LinkageMethod::from_name("single").unwrap(),
            LinkageMethod::Single
        );
        assert!(LinkageMethod::from_name("median").is_err());

        assert_eq!(
            DendrogramOrientation::from_name("top").unwrap(),
            DendrogramOrientation::Top
        );
        assert_eq!(
            DendrogramOrientation::from_name("bottom").unwrap(),
            DendrogramOrientation::Bottom
        );
        assert_eq!(
            DendrogramOrientation::from_name("left").unwrap(),
            DendrogramOrientation::Left
        );
        assert_eq!(
            DendrogramOrientation::from_name("right").unwrap(),
            DendrogramOrientation::Right
        );
        assert!(DendrogramOrientation::from_name("diagonal").is_err());
    }

    #[test]
    fn all_nan_and_disjoint_pairs_do_not_collapse_to_zero_distance() {
        // Two well-separated clusters plus one all-NaN row (index 4).
        let data = [
            0.0,
            0.1,
            -0.1, // 0 -> A
            0.2,
            -0.1,
            0.1, // 1 -> A
            10.0,
            10.1,
            9.9, // 2 -> B
            9.8,
            10.2,
            10.0, // 3 -> B
            f64::NAN,
            f64::NAN,
            f64::NAN, // 4 -> all-NaN
        ];

        // Pairwise Euclidean/Manhattan distances for row 4 should equal max finite distance (> 15.0), not 0.0.
        for metric in [DistanceMetric::Euclidean, DistanceMetric::Manhattan] {
            let pdist = pairwise_distances(&data, 5, 3, metric).unwrap();
            let finite_max = pdist[2].max(pdist[3]).max(pdist[7]).max(pdist[8]);
            assert!(finite_max > 15.0);
            for j in 0..4 {
                assert!(
                    (pdist[4 * 5 + j] - finite_max).abs() < 1e-12,
                    "{metric:?}: all-NaN row distance to row {j} was {}, expected {finite_max}",
                    pdist[4 * 5 + j]
                );
            }
        }

        // Under Single, Average, Complete, and Ward, the all-NaN row must NOT bridge clusters
        // at height 0.0 or merge immediately with row 0 at height 0.0.
        for method in [
            LinkageMethod::Single,
            LinkageMethod::Average,
            LinkageMethod::Complete,
            LinkageMethod::Ward,
        ] {
            let nodes = compute_linkage(&data, 5, 3, DistanceMetric::Euclidean, method).unwrap();
            assert_eq!(nodes.len(), 4);
            // First two merges must be intra-cluster ({0,1} and {2,3}) at small height (< 1.0).
            assert!(nodes[0].distance < 1.0 && nodes[1].distance < 1.0);
            assert!(
                (nodes[0].left < 4 && nodes[0].right < 4)
                    && (nodes[1].left < 4 && nodes[1].right < 4),
                "{method:?}: all-NaN row merged prematurely: {nodes:?}"
            );
            // Inter-cluster merges must remain large (> 15.0), never collapsed to 0.0.
            assert!(nodes[2].distance > 15.0, "{method:?}: nodes={nodes:?}");
            assert!(nodes[3].distance > 15.0, "{method:?}: nodes={nodes:?}");
        }

        // Disjoint-finite pair in Euclidean/Manhattan when NO finite pair exists yields 0.0 safely.
        let all_disjoint = [1.0, f64::NAN, f64::NAN, 2.0];
        let d_eucl = pairwise_distances(&all_disjoint, 2, 2, DistanceMetric::Euclidean).unwrap();
        assert_eq!(d_eucl[1], 0.0);

        // Correlation returns neutral 1.0 for valid == 0 and valid == 1; Cosine returns 1.0 for valid == 0.
        let one_shared = [1.0, f64::NAN, 100.0, 2.0];
        assert_eq!(
            row_distance(
                &one_shared[0..2],
                &one_shared[2..4],
                DistanceMetric::Correlation
            ),
            Some(1.0)
        );
        assert_eq!(
            row_distance(
                &all_disjoint[0..2],
                &all_disjoint[2..4],
                DistanceMetric::Correlation
            ),
            Some(1.0)
        );
        assert_eq!(
            row_distance(
                &all_disjoint[0..2],
                &all_disjoint[2..4],
                DistanceMetric::Cosine
            ),
            Some(1.0)
        );
    }

    #[test]
    fn ward_overflow_saturates_finitely_and_preserves_cluster_separation() {
        // 28 rows at +1e308 interleaved with 28 rows at -1e308.
        let n_per_cluster = 28usize;
        let n_rows = n_per_cluster * 2;
        let mut data = Vec::with_capacity(n_rows * 2);
        for i in 0..n_rows {
            let v = if i % 2 == 0 { 1e308 } else { -1e308 };
            data.push(v);
            data.push(v);
        }

        let layout = hierarchical_cluster(
            &data,
            n_rows,
            2,
            DistanceMetric::Euclidean,
            LinkageMethod::Ward,
        )
        .unwrap();
        assert!(is_bijection(&layout.leaf_order, n_rows));
        assert!(
            layout.max_height.is_finite() && layout.max_height > 1e300,
            "Ward max_height collapsed or overflowed: {}",
            layout.max_height
        );
        // The two clusters must remain cleanly separated into halves.
        let first_parity = layout.leaf_order[0] % 2;
        assert!(
            layout.leaf_order[..n_per_cluster]
                .iter()
                .all(|&idx| idx % 2 == first_parity)
        );
        assert!(
            layout.leaf_order[n_per_cluster..]
                .iter()
                .all(|&idx| idx % 2 == 1 - first_parity)
        );

        // apply_dendrogram must keep xlim/ylim finite even when max_height == f64::MAX.
        let extreme_layout = DendrogramLayout {
            leaf_order: vec![0, 1],
            segments: vec![([0.0, 0.0, 1.0, 1.0], [0.0, f64::MAX, f64::MAX, 0.0])],
            max_height: f64::MAX,
        };
        let theme = Theme::ultraplot();
        for orient in [
            DendrogramOrientation::Top,
            DendrogramOrientation::Bottom,
            DendrogramOrientation::Left,
            DendrogramOrientation::Right,
        ] {
            let mut ax = test_axes();
            apply_dendrogram(&mut ax, &extreme_layout, orient, None, 1.0, &theme);
            let (x0, x1) = ax.config.xlim.unwrap();
            let (y0, y1) = ax.config.ylim.unwrap();
            assert!(
                x0.is_finite() && x1.is_finite(),
                "{orient:?}: xlim=({x0}, {x1})"
            );
            assert!(
                y0.is_finite() && y1.is_finite(),
                "{orient:?}: ylim=({y0}, {y1})"
            );
            assert_eq!(ax.series.len(), 1);
        }
    }

    #[test]
    fn small_scale_ward_and_distances_do_not_underflow() {
        // Scale analytical Ward test points by 1e-200 (< 1e-154 where squaring underflows to 0.0).
        let s = 1e-200_f64;
        let data = [0.0, 2.0 * s, 4.0 * s, 10.0 * s];

        let pdist = pairwise_distances(&data, 4, 1, DistanceMetric::Euclidean).unwrap();
        assert!((pdist[1] - 2.0 * s).abs() <= 1e-212);
        assert!((pdist[3] - 10.0 * s).abs() <= 1e-211);

        let ward =
            compute_linkage(&data, 4, 1, DistanceMetric::Euclidean, LinkageMethod::Ward).unwrap();
        assert_eq!(ward.len(), 3);
        assert!((ward[0].distance - 2.0 * s).abs() <= 1e-212);
        assert!((ward[1].distance - 12.0_f64.sqrt() * s).abs() <= 1e-211);
        assert!((ward[2].distance - 96.0_f64.sqrt() * s).abs() <= 1e-211);

        // Anti-correlated and orthogonal ~1e-16 and ~1e-200 vectors must NOT collapse to 0.0.
        for scale in [1e-16_f64, 1e-200_f64] {
            let u = [scale, -scale];
            let v_anti = [-scale, scale];
            let d_corr = row_distance(&u, &v_anti, DistanceMetric::Correlation).unwrap();
            assert!(
                (d_corr - 2.0).abs() < 1e-12,
                "Correlation collapsed at scale {scale:e}: got {d_corr}"
            );

            let c1 = [scale, 0.0];
            let c2 = [0.0, scale];
            let c3 = [-scale, 0.0];
            let d_cos_orth = row_distance(&c1, &c2, DistanceMetric::Cosine).unwrap();
            let d_cos_anti = row_distance(&c1, &c3, DistanceMetric::Cosine).unwrap();
            assert!(
                (d_cos_orth - 1.0).abs() < 1e-12,
                "Cosine orthogonal collapsed at scale {scale:e}: got {d_cos_orth}"
            );
            assert!(
                (d_cos_anti - 2.0).abs() < 1e-12,
                "Cosine anti-parallel collapsed at scale {scale:e}: got {d_cos_anti}"
            );
        }
    }

    #[test]
    fn ward_rejects_non_euclidean_metrics() {
        let data = [1.0, 2.0, 3.0, 4.0];
        for metric in [
            DistanceMetric::Correlation,
            DistanceMetric::Cosine,
            DistanceMetric::Manhattan,
        ] {
            assert!(matches!(
                compute_linkage(&data, 2, 2, metric, LinkageMethod::Ward),
                Err(CoreError::InvalidSpec(_))
            ));
            assert!(matches!(
                hierarchical_cluster(&data, 2, 2, metric, LinkageMethod::Ward),
                Err(CoreError::InvalidSpec(_))
            ));
            // Also rejected for singleton/empty matrices.
            assert!(matches!(
                hierarchical_cluster(&[1.0], 1, 1, metric, LinkageMethod::Ward),
                Err(CoreError::InvalidSpec(_))
            ));
        }
    }

    #[test]
    fn correlation_mean_and_average_linkage_avoid_overflow() {
        // Identical extreme constant rows [1e308, 1e308] must give correlation distance 0.0, not 1.0.
        let extreme_const = [1e308, 1e308];
        assert_eq!(
            row_distance(&extreme_const, &extreme_const, DistanceMetric::Correlation),
            Some(0.0)
        );
        // Anti-correlated extreme rows must give correlation distance 2.0.
        let a = [1e308, -1e308];
        let b = [-1e308, 1e308];
        let d_anti = row_distance(&a, &b, DistanceMetric::Correlation).unwrap();
        assert!((d_anti - 2.0).abs() < 1e-12);

        // Average linkage must not overflow (na * d_ac + nb * d_bc) before dividing by (na + nb).
        let d_avg = lance_williams(LinkageMethod::Average, 1e308, 1e308, 0.0, 100, 100, 1);
        assert!(d_avg.is_finite());
        assert!((d_avg - 1e308).abs() / 1e308 < 1e-12);

        let d_avg_mixed = lance_williams(LinkageMethod::Average, 2e307, 6e307, 0.0, 1000, 3000, 1);
        assert!(d_avg_mixed.is_finite());
        assert!((d_avg_mixed - 5e307).abs() / 5e307 < 1e-12);
    }
}
