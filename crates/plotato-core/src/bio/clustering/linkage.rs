use super::super::clinical_and_struct::{bio_clean_pos, bio_no_spines, bio_push_line};
use super::metric::*;
use crate::CoreError;
use crate::spec::{AxesSpec, StepMode};
use plotato_style::{Color, LineStyle, Theme};

/// Lance-Williams dissimilarity update for merging clusters `A` and `B` relative
/// to cluster `C`.
///
/// All four supported methods (`Ward`, `Average`, `Complete`, `Single`) are
/// reducible; clamping against tiny IEEE-754 undershoot guarantees strict
/// reducibility in floating point.
#[inline]
pub(super) fn lance_williams(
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
