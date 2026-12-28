use crate::CoreError;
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
pub(super) const MAX_FINITE_DISTANCE: f64 = f64::MAX * 0.25;

/// Validate that the chosen linkage method is mathematically compatible with
/// the chosen distance metric.
pub(super) fn validate_metric_method(
    metric: DistanceMetric,
    method: LinkageMethod,
) -> Result<(), CoreError> {
    if method == LinkageMethod::Ward && metric != DistanceMetric::Euclidean {
        return Err(CoreError::InvalidSpec(format!(
            "hierarchical_cluster: LinkageMethod::Ward requires DistanceMetric::Euclidean, got {metric:?}"
        )));
    }
    Ok(())
}

/// Sanitize a computed dissimilarity into `[0.0, MAX_FINITE_DISTANCE]`.
#[inline]
pub(super) fn sanitize_distance(d: f64) -> f64 {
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
pub(super) fn row_distance(u: &[f64], v: &[f64], metric: DistanceMetric) -> Option<f64> {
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
