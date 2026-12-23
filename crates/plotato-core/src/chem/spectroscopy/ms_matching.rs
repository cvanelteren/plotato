//! Mass-spectrum centroiding, peak matching, and cosine similarity.

use super::*;

// ---------------------------------------------------------------------------
// 4. MS/MS Mirror / Butterfly Plot
// ---------------------------------------------------------------------------

/// A matched peak pair between query and reference MS/MS spectra.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MsPeakMatch {
    /// Index into the query `m/z` and intensity slices.
    pub query_idx: usize,
    /// Index into the reference `m/z` and intensity slices.
    pub ref_idx: usize,
    /// Query peak `m/z`.
    pub query_mz: f64,
    /// Reference peak `m/z`.
    pub ref_mz: f64,
    /// Signed mass error `query_mz - ref_mz`.
    pub mz_error: f64,
}

/// Optional neutral-loss or `m/z` delta callout arrow between two peaks in an MS/MS plot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MsNeutralLoss {
    /// Starting `m/z` position.
    pub from_mz: f64,
    /// Target `m/z` position.
    pub to_mz: f64,
    /// Optional custom label (e.g. `"-H2O"`). When `None`, auto-formats `Delta m/z`.
    pub label: Option<String>,
    /// Place callout in the upper query half (`true`) or lower reference half (`false`).
    pub on_query: bool,
}

impl MsNeutralLoss {
    /// Construct a neutral-loss callout on the query (upper) spectrum half.
    pub fn new(from_mz: f64, to_mz: f64) -> Self {
        Self {
            from_mz,
            to_mz,
            label: None,
            on_query: true,
        }
    }

    /// Attach a custom neutral-loss label (e.g. `"-H2O (18.01 Da)"`).
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        let s = label.into();
        if !s.trim().is_empty() {
            self.label = Some(s);
        }
        self
    }

    /// Place the neutral-loss callout on the reference (lower) spectrum half.
    pub fn on_reference(mut self) -> Self {
        self.on_query = false;
        self
    }
}

/// Maximum component matrix entries (`rows * cols`) solved via exact Hungarian
/// matching before falling back to normalized-weight greedy matching.
const MAX_EXACT_MATCH_MATRIX_CELLS: usize = 262_144;

/// Centroid an MS/MS peak list by merging peaks within `mz_tolerance`.
///
/// Discards non-finite or non-positive peaks, sorts by ascending `m/z`, groups
/// peaks whose `m/z` falls within `mz_tolerance` of the cluster start, computes
/// each cluster's intensity-weighted mean `m/z` (using scale-normalized weights
/// to prevent overflow/underflow), and sums intensities.
pub fn centroid_ms_peaks(mz: &[f64], intensity: &[f64], mz_tolerance: f64) -> (Vec<f64>, Vec<f64>) {
    if mz.len() != intensity.len() || !mz_tolerance.is_finite() || mz_tolerance < 0.0 {
        return (Vec::new(), Vec::new());
    }

    let mut valid: Vec<(f64, f64)> = mz
        .iter()
        .zip(intensity.iter())
        .filter(|(m, y)| m.is_finite() && y.is_finite() && **y > 0.0)
        .map(|(&m, &y)| (m, y))
        .collect();
    if valid.is_empty() {
        return (Vec::new(), Vec::new());
    }
    valid.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut out_mz = Vec::with_capacity(valid.len());
    let mut out_int = Vec::with_capacity(valid.len());

    let mut i = 0usize;
    while i < valid.len() {
        let start_mz = valid[i].0;
        let mut j = i + 1;
        while j < valid.len() && (valid[j].0 - start_mz) <= mz_tolerance {
            j += 1;
        }
        if j == i + 1 {
            out_mz.push(valid[i].0);
            out_int.push(valid[i].1);
        } else {
            let max_y = valid[i..j].iter().map(|&(_, y)| y).fold(0.0_f64, f64::max);
            let mut w_sum = 0.0_f64;
            let mut weighted_offset = 0.0_f64;
            let mut int_sum = 0.0_f64;
            for &(m, y) in &valid[i..j] {
                let w = y / max_y;
                w_sum += w;
                weighted_offset += w * (m - start_mz);
                int_sum += y;
            }
            let mean_mz = if w_sum > 0.0 {
                start_mz + weighted_offset / w_sum
            } else {
                start_mz
            };
            out_mz.push(mean_mz);
            out_int.push(int_sum);
        }
        i = j;
    }

    (out_mz, out_int)
}

#[derive(Debug, Clone, Copy)]
struct AggregatedMsPeak {
    mz: f64,
    norm_int: f64,
    orig_idx: usize,
}

pub(super) fn max_positive_finite(mz: &[f64], intensity: &[f64]) -> f64 {
    mz.iter()
        .zip(intensity.iter())
        .filter(|(m, y)| m.is_finite() && y.is_finite() && **y > 0.0)
        .map(|(_, &y)| y)
        .fold(0.0_f64, f64::max)
}

/// Filter valid finite positive peaks, normalize intensities by the spectrum maximum
/// (preventing overflow/underflow), sort by ascending `m/z`, and aggregate exact-duplicate
/// `m/z` entries by summing their normalized intensities while retaining the strongest
/// original index in each exact-duplicate group.
fn prepare_ms_peaks(mz: &[f64], intensity: &[f64]) -> Vec<AggregatedMsPeak> {
    if mz.len() != intensity.len() {
        return Vec::new();
    }
    let raw_max = max_positive_finite(mz, intensity);
    if raw_max <= 0.0 || !raw_max.is_finite() {
        return Vec::new();
    }

    let mut sorted: Vec<(f64, f64, usize)> = mz
        .iter()
        .zip(intensity.iter())
        .enumerate()
        .filter(|&(_, (m, y))| m.is_finite() && y.is_finite() && *y > 0.0)
        .map(|(idx, (&m, &y))| (m, y / raw_max, idx))
        .collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));

    let mut agg: Vec<AggregatedMsPeak> = Vec::with_capacity(sorted.len());
    let mut i = 0usize;
    let mut agg_max = 0.0_f64;
    while i < sorted.len() {
        let cur_mz = sorted[i].0;
        let mut sum_int = sorted[i].1;
        let mut best_int = sorted[i].1;
        let mut rep_idx = sorted[i].2;
        let mut j = i + 1;
        while j < sorted.len() && sorted[j].0 == cur_mz {
            let yj = sorted[j].1;
            sum_int += yj;
            if yj > best_int {
                best_int = yj;
                rep_idx = sorted[j].2;
            }
            j += 1;
        }
        agg_max = agg_max.max(sum_int);
        agg.push(AggregatedMsPeak {
            mz: cur_mz,
            norm_int: sum_int,
            orig_idx: rep_idx,
        });
        i = j;
    }

    if agg_max > 0.0 && agg_max != 1.0 {
        for p in &mut agg {
            p.norm_int /= agg_max;
        }
    }
    agg
}

/// Exact `O(rows^2 * cols)` shortest-augmenting-path Hungarian solver minimizing
/// total assignment cost over a `rows x cols` matrix (`rows <= cols`).
fn hungarian_min_cost(rows: usize, cols: usize, cost: &[f64]) -> Vec<usize> {
    let mut u = vec![0.0_f64; rows + 1];
    let mut v = vec![0.0_f64; cols + 1];
    let mut p = vec![0usize; cols + 1];
    let mut way = vec![0usize; cols + 1];
    let mut minv = vec![0.0_f64; cols + 1];
    let mut used = vec![false; cols + 1];

    for i in 1..=rows {
        p[0] = i;
        let mut j0 = 0usize;
        minv.fill(f64::INFINITY);
        used.fill(false);

        loop {
            used[j0] = true;
            let i0 = p[j0];
            let row_off = (i0 - 1) * cols;
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;

            for j in 1..=cols {
                if !used[j] {
                    let cur = cost[row_off + (j - 1)] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }

            if !delta.is_finite() {
                break;
            }

            for j in 0..=cols {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }

        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut row_to_col = vec![0usize; rows];
    for j in 1..=cols {
        if p[j] > 0 {
            row_to_col[p[j] - 1] = j - 1;
        }
    }
    row_to_col
}

/// Exact maximum-weight one-to-one bipartite matching on prepared (sorted, normalized)
/// peak lists using sorted two-pointer tolerance windowing and per-component Hungarian
/// optimization.
fn match_ms_peaks_internal(
    q_peaks: &[AggregatedMsPeak],
    r_peaks: &[AggregatedMsPeak],
    mz_tolerance: f64,
) -> Vec<(usize, usize)> {
    if q_peaks.is_empty() || r_peaks.is_empty() || !mz_tolerance.is_finite() || mz_tolerance < 0.0 {
        return Vec::new();
    }

    let nq = q_peaks.len();
    let nr = r_peaks.len();
    // q_adj[qi] holds (rj, normalized_weight, abs_mz_error).
    let mut q_adj: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); nq];
    let mut r_adj: Vec<Vec<usize>> = vec![Vec::new(); nr];

    // Two-pointer windowing over sorted m/z arrays: O((|Q| + |R|) + |edges|).
    let mut r_lo = 0usize;
    for (qi, qp) in q_peaks.iter().enumerate() {
        while r_lo < nr && r_peaks[r_lo].mz < qp.mz && (qp.mz - r_peaks[r_lo].mz) > mz_tolerance {
            r_lo += 1;
        }
        let mut rj = r_lo;
        while rj < nr {
            let rm = r_peaks[rj].mz;
            if rm > qp.mz && (rm - qp.mz) > mz_tolerance {
                break;
            }
            let err = (qp.mz - rm).abs();
            if err <= mz_tolerance {
                let w = qp.norm_int * r_peaks[rj].norm_int;
                q_adj[qi].push((rj, w, err));
                r_adj[rj].push(qi);
            }
            rj += 1;
        }
    }

    // Solve each connected component of the tolerance bipartite graph independently.
    let mut vis_q = vec![false; nq];
    let mut vis_r = vec![false; nr];
    let mut matched: Vec<(usize, usize)> = Vec::new();

    for start_q in 0..nq {
        if vis_q[start_q] || q_adj[start_q].is_empty() {
            continue;
        }

        let mut comp_q = Vec::new();
        let mut comp_r = Vec::new();
        let mut queue_q = vec![start_q];
        vis_q[start_q] = true;

        let mut head_q = 0usize;
        let mut queue_r = Vec::new();
        let mut head_r = 0usize;

        while head_q < queue_q.len() || head_r < queue_r.len() {
            while head_q < queue_q.len() {
                let qi = queue_q[head_q];
                head_q += 1;
                comp_q.push(qi);
                for &(rj, _, _) in &q_adj[qi] {
                    if !vis_r[rj] {
                        vis_r[rj] = true;
                        queue_r.push(rj);
                    }
                }
            }
            while head_r < queue_r.len() {
                let rj = queue_r[head_r];
                head_r += 1;
                comp_r.push(rj);
                for &qi in &r_adj[rj] {
                    if !vis_q[qi] {
                        vis_q[qi] = true;
                        queue_q.push(qi);
                    }
                }
            }
        }

        // Fast path: 1-to-K component.
        if comp_q.len() == 1 {
            let qi = comp_q[0];
            if let Some(&(best_rj, _, _)) = q_adj[qi].iter().max_by(|a, b| {
                a.1.total_cmp(&b.1)
                    .then_with(|| b.2.total_cmp(&a.2))
                    .then_with(|| r_peaks[b.0].orig_idx.cmp(&r_peaks[a.0].orig_idx))
            }) {
                matched.push((qi, best_rj));
            }
            continue;
        }

        // Fast path: K-to-1 component.
        if comp_r.len() == 1 {
            let rj = comp_r[0];
            if let Some((best_qi, _, _)) = comp_q
                .iter()
                .filter_map(|&qi| {
                    q_adj[qi]
                        .iter()
                        .find(|&&(j, _, _)| j == rj)
                        .map(|&(_, w, err)| (qi, w, err))
                })
                .max_by(|a, b| {
                    a.1.total_cmp(&b.1)
                        .then_with(|| b.2.total_cmp(&a.2))
                        .then_with(|| q_peaks[b.0].orig_idx.cmp(&q_peaks[a.0].orig_idx))
                })
            {
                matched.push((best_qi, rj));
            }
            continue;
        }

        comp_q.sort_unstable();
        comp_r.sort_unstable();
        let cn = comp_q.len();
        let cm = comp_r.len();

        if cn.saturating_mul(cm) <= MAX_EXACT_MATCH_MATRIX_CELLS {
            let transposed = cn > cm;
            let (rows, cols) = if transposed { (cm, cn) } else { (cn, cm) };
            let mut cost = vec![0.0_f64; rows * cols];
            let mut has_edge = vec![false; rows * cols];

            for (lq, &qi) in comp_q.iter().enumerate() {
                for &(rj, w, err) in &q_adj[qi] {
                    if let Ok(lr) = comp_r.binary_search(&rj) {
                        let tie = if mz_tolerance > 0.0 {
                            1.0 - 1e-12 * (err / mz_tolerance).clamp(0.0, 1.0)
                        } else {
                            1.0
                        };
                        let profit = w * tie;
                        let (row, col) = if transposed { (lr, lq) } else { (lq, lr) };
                        let cell = row * cols + col;
                        cost[cell] = -profit;
                        has_edge[cell] = true;
                    }
                }
            }

            let assignment = hungarian_min_cost(rows, cols, &cost);
            for (row, col) in assignment.into_iter().enumerate() {
                if has_edge[row * cols + col] {
                    let (lq, lr) = if transposed { (col, row) } else { (row, col) };
                    matched.push((comp_q[lq], comp_r[lr]));
                }
            }
        } else {
            // Defensive fallback for extreme dense components: greedy by normalized weight.
            let mut edges: Vec<(usize, usize, f64, f64)> = Vec::new();
            for &qi in &comp_q {
                for &(rj, w, err) in &q_adj[qi] {
                    edges.push((qi, rj, w, err));
                }
            }
            edges.sort_by(|a, b| {
                b.2.total_cmp(&a.2)
                    .then_with(|| a.3.total_cmp(&b.3))
                    .then_with(|| q_peaks[a.0].orig_idx.cmp(&q_peaks[b.0].orig_idx))
                    .then_with(|| r_peaks[a.1].orig_idx.cmp(&r_peaks[b.1].orig_idx))
            });
            let mut used_q = vec![false; cn];
            let mut used_r = vec![false; cm];
            for (qi, rj, _, _) in edges {
                if let (Ok(lq), Ok(lr)) = (comp_q.binary_search(&qi), comp_r.binary_search(&rj))
                    && !used_q[lq]
                    && !used_r[lr]
                {
                    used_q[lq] = true;
                    used_r[lr] = true;
                    matched.push((qi, rj));
                }
            }
        }
    }

    matched.sort_by(|&(qi_a, rj_a), &(qi_b, rj_b)| {
        q_peaks[qi_a]
            .mz
            .total_cmp(&q_peaks[qi_b].mz)
            .then_with(|| q_peaks[qi_a].orig_idx.cmp(&q_peaks[qi_b].orig_idx))
            .then_with(|| r_peaks[rj_a].orig_idx.cmp(&r_peaks[rj_b].orig_idx))
    });
    matched
}

fn build_ms_peak_matches(
    q_peaks: &[AggregatedMsPeak],
    r_peaks: &[AggregatedMsPeak],
    pairs: Vec<(usize, usize)>,
) -> Vec<MsPeakMatch> {
    pairs
        .into_iter()
        .map(|(qi, rj)| {
            let (qp, rp) = (q_peaks[qi], r_peaks[rj]);
            MsPeakMatch {
                query_idx: qp.orig_idx,
                ref_idx: rp.orig_idx,
                query_mz: qp.mz,
                ref_mz: rp.mz,
                mz_error: qp.mz - rp.mz,
            }
        })
        .collect()
}

/// Optimal one-to-one peak matching between query and reference MS/MS spectra within `mz_tolerance`.
pub fn match_ms_peaks(
    query_mz: &[f64],
    query_int: &[f64],
    ref_mz: &[f64],
    ref_int: &[f64],
    mz_tolerance: f64,
) -> Vec<MsPeakMatch> {
    if query_mz.len() != query_int.len()
        || ref_mz.len() != ref_int.len()
        || !mz_tolerance.is_finite()
        || mz_tolerance < 0.0
    {
        return Vec::new();
    }

    let q_peaks = prepare_ms_peaks(query_mz, query_int);
    let r_peaks = prepare_ms_peaks(ref_mz, ref_int);
    let pairs = match_ms_peaks_internal(&q_peaks, &r_peaks, mz_tolerance);
    build_ms_peak_matches(&q_peaks, &r_peaks, pairs)
}

/// Compute exact spectral cosine similarity in `[0.0, 1.0]` and optimally matched peak pairs.
pub fn ms_cosine_similarity(
    query_mz: &[f64],
    query_int: &[f64],
    ref_mz: &[f64],
    ref_int: &[f64],
    mz_tolerance: f64,
) -> (f64, Vec<MsPeakMatch>) {
    if query_mz.len() != query_int.len()
        || ref_mz.len() != ref_int.len()
        || !mz_tolerance.is_finite()
        || mz_tolerance < 0.0
    {
        return (0.0, Vec::new());
    }

    let q_peaks = prepare_ms_peaks(query_mz, query_int);
    let r_peaks = prepare_ms_peaks(ref_mz, ref_int);
    if q_peaks.is_empty() || r_peaks.is_empty() {
        return (0.0, Vec::new());
    }

    let q_norm_sq: f64 = q_peaks.iter().map(|p| p.norm_int * p.norm_int).sum();
    let r_norm_sq: f64 = r_peaks.iter().map(|p| p.norm_int * p.norm_int).sum();
    if q_norm_sq <= 0.0 || r_norm_sq <= 0.0 || !q_norm_sq.is_finite() || !r_norm_sq.is_finite() {
        return (0.0, Vec::new());
    }

    let pairs = match_ms_peaks_internal(&q_peaks, &r_peaks, mz_tolerance);
    if pairs.is_empty() {
        return (0.0, Vec::new());
    }

    let dot: f64 = pairs
        .iter()
        .map(|&(qi, rj)| q_peaks[qi].norm_int * r_peaks[rj].norm_int)
        .sum();
    let denom = q_norm_sq.sqrt() * r_norm_sq.sqrt();
    let score = if denom > 0.0 && denom.is_finite() {
        (dot / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };

    (score, build_ms_peak_matches(&q_peaks, &r_peaks, pairs))
}
