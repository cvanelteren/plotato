//! Pure-Rust analytical spectroscopy plotting primitives for Plotato.
//!
//! All primitives emit standard [`SeriesSpec`], [`PatchSpec`], and [`AnnotationSpec`]
//! nodes into [`AxesSpec`] so SVG, CPU PNG, WGPU, PDF, Typst, and interactive HTML
//! backends render them identically:
//! - [`pick_peaks`] and [`deconflict_label_positions`] -- topographic prominence peak
//!   picker and collision-free 1D label layout.
//! - [`apply_nmr_spectrum`] -- inverted chemical-shift axis, crisp spectrum trace,
//!   deconflicted peak callouts with leader lines, stepped cumulative integration
//!   curves with normalized integrals, and optional J-coupling multiplet trees.
//! - [`apply_ir_spectrum`] -- transmittance (`%T`) and absorbance modes, inverted
//!   wavenumber axis (`4000 -> 400 cm^-1`), functional-group region shading, and
//!   peak wavenumber callouts.
//! - [`apply_ms_mirror`] -- MS/MS mirror / butterfly stick spectrum with matched vs.
//!   unmatched peak highlighting, exact cosine similarity badge, and optional
//!   neutral-loss / `m/z` delta callout arrows.

use super::{
    effective_x_bounds, finite_bounds_xy, finite_runs_xy, make_annotation, make_arrow, make_hline,
    make_line_series, sanitize_positive, sort_finite_indices_asc, srgb_hex, trimmed_non_empty,
    validate_non_negative_finite, validate_positive_finite, validate_same_len,
};
use crate::CoreError;
use crate::spec::{AxesSpec, PatchSpec};
use plotato_style::{Color, FontWeight, HatchPattern, LineStyle, TextAlign, TextVAlign, Theme};
use serde::{Deserialize, Serialize};

mod ir;
mod ms_matching;
mod ms_mirror;
mod nmr;

pub use ir::*;
pub use ms_matching::*;
pub use ms_mirror::*;
pub use nmr::*;

// ---------------------------------------------------------------------------
// Palette constants (colorblind-friendly, high-contrast publication defaults)
// ---------------------------------------------------------------------------

const DEFAULT_NMR_COLOR: Color = srgb_hex(27, 54, 93);

const DEFAULT_INTEGRAL_COLOR: Color = srgb_hex(192, 57, 43);

const DEFAULT_MULTIPLET_COLOR: Color = srgb_hex(43, 108, 176);

const DEFAULT_IR_COLOR: Color = srgb_hex(30, 58, 95);

const DEFAULT_MS_QUERY_MATCHED: Color = srgb_hex(31, 119, 180);

const DEFAULT_MS_QUERY_UNMATCHED: Color = srgb_hex(152, 178, 198);

const DEFAULT_MS_REF_MATCHED: Color = srgb_hex(214, 39, 40);

const DEFAULT_MS_REF_UNMATCHED: Color = srgb_hex(216, 163, 163);

const DEFAULT_NEUTRAL_LOSS_COLOR: Color = srgb_hex(184, 107, 0);

const DEFAULT_IR_OH_COLOR: Color = srgb_hex(52, 152, 219);

const DEFAULT_IR_CH_COLOR: Color = srgb_hex(46, 160, 110);

const DEFAULT_IR_CO_COLOR: Color = srgb_hex(230, 126, 34);

const DEFAULT_IR_FINGERPRINT_COLOR: Color = srgb_hex(127, 140, 141);

/// Maximum number of splitting levels allowed in a J-coupling multiplet tree (`2^8 = 256` leaves).
const MAX_MULTIPLET_DEPTH: usize = 8;

// ---------------------------------------------------------------------------
// 1. Peak Picker & 1D Label Deconfliction
// ---------------------------------------------------------------------------

/// Ranking criterion used for greedy non-maximum suppression in peak picking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PeakPriority {
    /// Prefer peaks with larger topographic prominence (robust against sloping/curved baselines).
    #[default]
    Prominence,
    /// Prefer peaks with larger absolute height.
    Height,
}

/// Detect prominent local maxima in a 1D spectrum `(x, y)`.
///
/// Works on both ascending and descending `x` arrays (common in NMR and IR
/// exports), splits non-finite `(x, y)` dropouts into independent contiguous
/// runs so gaps are never bridged, preserves local sample order across
/// duplicate `x` values on descending traces, resolves flat-top plateaus at
/// their midpoint, computes exact topographic prominence in `O(N)` time,
/// enforces prominence `>= prominence`, applies greedy prominence-descending
/// non-maximum suppression with minimum horizontal spacing `min_distance_x`,
/// and returns up to `max_peaks` original indices ordered by ascending `x`.
pub fn pick_peaks(
    x: &[f64],
    y: &[f64],
    prominence: f64,
    min_distance_x: f64,
    max_peaks: usize,
) -> Vec<usize> {
    pick_peaks_with_priority(
        x,
        y,
        prominence,
        min_distance_x,
        max_peaks,
        PeakPriority::Prominence,
    )
}

/// Detect prominent local maxima in a 1D spectrum `(x, y)` with explicit NMS priority.
///
/// See [`pick_peaks`] for full details on finite-run splitting, plateau midpoint
/// resolution, and `O(N)` topographic prominence calculation.
pub fn pick_peaks_with_priority(
    x: &[f64],
    y: &[f64],
    prominence: f64,
    min_distance_x: f64,
    max_peaks: usize,
    priority: PeakPriority,
) -> Vec<usize> {
    if x.len() != y.len() || x.len() < 3 || max_peaks == 0 {
        return Vec::new();
    }

    let min_prom = if prominence.is_finite() {
        prominence.max(0.0)
    } else {
        0.0
    };
    let min_dx = if min_distance_x.is_finite() && min_distance_x > 0.0 {
        min_distance_x
    } else {
        0.0
    };

    struct PeakCandidate {
        orig_idx: usize,
        height: f64,
        prom: f64,
        half_prom: f64,
    }

    let mut candidates: Vec<PeakCandidate> = Vec::new();

    // Split input into contiguous finite runs so NaN/Inf dropouts are never bridged.
    for range in finite_runs_xy(x, y) {
        if range.len() < 3 {
            continue;
        }
        let mut run: Vec<usize> = range.collect();
        if !run.windows(2).all(|w| x[w[0]] <= x[w[1]]) {
            if run.windows(2).all(|w| x[w[0]] >= x[w[1]]) {
                // Reversing a descending trace preserves local adjacency across duplicate x.
                run.reverse();
            } else {
                let descending_trend = x[run[0]] > x[run[run.len() - 1]];
                run.sort_by(|&a, &b| {
                    x[a].total_cmp(&x[b]).then_with(|| {
                        if descending_trend {
                            b.cmp(&a)
                        } else {
                            a.cmp(&b)
                        }
                    })
                });
            }
        }

        let (left_min, right_min) = compute_run_prominence_bounds(&run, y);
        let m = run.len();
        let mut k = 1usize;
        while k + 1 < m {
            let y_curr = y[run[k]];
            if y_curr > y[run[k - 1]] {
                let mut right = k;
                while right + 1 < m && y[run[right + 1]] == y_curr {
                    right += 1;
                }
                if right + 1 < m && y[run[right + 1]] < y_curr {
                    let mid = (k + right) / 2;
                    let saddle = left_min[mid].max(right_min[mid]);
                    let prom = y_curr - saddle;
                    let half_prom = 0.5 * y_curr - 0.5 * saddle;
                    if !prom.is_nan() && prom >= min_prom {
                        candidates.push(PeakCandidate {
                            orig_idx: run[mid],
                            height: y_curr,
                            prom,
                            half_prom,
                        });
                    }
                }
                k = right + 1;
            } else {
                k += 1;
            }
        }
    }

    if candidates.is_empty() {
        return Vec::new();
    }

    match priority {
        PeakPriority::Prominence => {
            candidates.sort_by(|a, b| {
                b.prom
                    .total_cmp(&a.prom)
                    .then_with(|| b.half_prom.total_cmp(&a.half_prom))
                    .then_with(|| b.height.total_cmp(&a.height))
                    .then_with(|| x[a.orig_idx].total_cmp(&x[b.orig_idx]))
                    .then_with(|| a.orig_idx.cmp(&b.orig_idx))
            });
        }
        PeakPriority::Height => {
            candidates.sort_by(|a, b| {
                b.height
                    .total_cmp(&a.height)
                    .then_with(|| b.prom.total_cmp(&a.prom))
                    .then_with(|| b.half_prom.total_cmp(&a.half_prom))
                    .then_with(|| x[a.orig_idx].total_cmp(&x[b.orig_idx]))
                    .then_with(|| a.orig_idx.cmp(&b.orig_idx))
            });
        }
    }

    let mut accepted: Vec<usize> = Vec::with_capacity(max_peaks.min(candidates.len()));
    for cand in candidates {
        if accepted.len() >= max_peaks {
            break;
        }
        let x_cand = x[cand.orig_idx];
        let too_close =
            min_dx > 0.0 && accepted.iter().any(|&acc| (x_cand - x[acc]).abs() < min_dx);
        if !too_close {
            accepted.push(cand.orig_idx);
        }
    }

    // Return indices ordered by ascending x for deterministic downstream layout.
    accepted.sort_by(|&a, &b| x[a].total_cmp(&x[b]).then_with(|| a.cmp(&b)));
    accepted
}

/// Exact `O(N)` topographic prominence left/right valley minima via monotonic stacks.
fn compute_run_prominence_bounds(run: &[usize], y: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let m = run.len();
    let mut stack: Vec<(f64, f64)> = Vec::with_capacity(m);
    let mut sweep = |indices: Box<dyn Iterator<Item = usize>>| -> Vec<f64> {
        let mut out = vec![0.0; m];
        stack.clear();
        for k in indices {
            let v = y[run[k]];
            let mut cur_min = v;
            while let Some(&(top_val, top_min)) = stack.last() {
                if top_val <= v {
                    cur_min = cur_min.min(top_min);
                    stack.pop();
                } else {
                    break;
                }
            }
            out[k] = cur_min;
            stack.push((v, cur_min));
        }
        out
    };
    let left_min = sweep(Box::new(0..m));
    let right_min = sweep(Box::new((0..m).rev()));
    (left_min, right_min)
}

fn scatter_sorted(xs: &[f64], sorted_idx: &[usize], pos: &[f64]) -> Vec<f64> {
    let mut out = xs.to_vec();
    for (&slot, &val) in sorted_idx.iter().zip(pos.iter()) {
        out[slot] = val;
    }
    out
}

/// Deconflict 1D label positions so adjacent peak callouts never collide.
pub fn deconflict_label_positions(xs: &[f64], min_sep: f64) -> Vec<f64> {
    if xs.len() <= 1 || !min_sep.is_finite() || min_sep <= 0.0 {
        return xs.to_vec();
    }

    let sorted_idx = sort_finite_indices_asc(xs);
    if sorted_idx.len() <= 1 {
        return xs.to_vec();
    }

    let orig: Vec<f64> = sorted_idx.iter().map(|&i| xs[i]).collect();
    let mut pos = orig.clone();
    let n = pos.len();

    // Stage 1: Greedy iterative pairwise repulsion with soft spring pull toward orig.
    let tol = min_sep * 1e-9;
    for _ in 0..96 {
        let mut max_overlap = 0.0_f64;
        for i in 0..(n - 1) {
            let gap = pos[i + 1] - pos[i];
            if gap < min_sep {
                let overlap = min_sep - gap;
                max_overlap = max_overlap.max(overlap);
                let push = 0.5 * overlap;
                pos[i] -= push;
                pos[i + 1] += push;
            }
        }
        if max_overlap <= tol {
            break;
        }
        for i in 0..n {
            pos[i] += 0.05 * (orig[i] - pos[i]);
        }
    }

    // Stage 2: Exact O(N) PAV fallback whenever any residual overlap remains.
    if pos.windows(2).any(|w| w[1] - w[0] < min_sep - tol) {
        pos = pav_min_separation_impl(&orig, min_sep, None);
    }

    scatter_sorted(xs, &sorted_idx, &pos)
}

/// Deconflict 1D label positions within `[x_min, x_max]` via exact bounded PAV.
pub fn deconflict_label_positions_bounded(
    xs: &[f64],
    min_sep: f64,
    x_min: f64,
    x_max: f64,
) -> Vec<f64> {
    if !x_min.is_finite() || !x_max.is_finite() {
        return deconflict_label_positions(xs, min_sep);
    }
    let (lo, hi) = (x_min.min(x_max), x_min.max(x_max));
    if xs.is_empty() {
        return Vec::new();
    }

    let sorted_idx = sort_finite_indices_asc(xs);
    if sorted_idx.is_empty() {
        return xs.to_vec();
    }
    if sorted_idx.len() == 1 {
        let mut out = xs.to_vec();
        let idx = sorted_idx[0];
        out[idx] = xs[idx].clamp(lo, hi);
        return out;
    }

    let orig: Vec<f64> = sorted_idx.iter().map(|&i| xs[i]).collect();
    let max_feasible_sep = ((hi - lo) / ((orig.len() - 1) as f64)).max(0.0);
    let eff_sep = if min_sep.is_finite() && min_sep > 0.0 {
        min_sep.min(max_feasible_sep)
    } else {
        0.0
    };
    let pos = pav_min_separation_impl(&orig, eff_sep, Some((lo, hi)));
    scatter_sorted(xs, &sorted_idx, &pos)
}

fn pav_min_separation_impl(orig: &[f64], min_sep: f64, bounds: Option<(f64, f64)>) -> Vec<f64> {
    struct Block {
        start: usize,
        end: usize, // inclusive
        sum: f64,
    }

    impl Block {
        fn mean(&self) -> f64 {
            self.sum / ((self.end - self.start + 1) as f64)
        }
    }

    let n = orig.len();
    let mut blocks: Vec<Block> = Vec::with_capacity(n);

    for (i, &x) in orig.iter().enumerate() {
        let z = x - (i as f64) * min_sep;
        blocks.push(Block {
            start: i,
            end: i,
            sum: z,
        });
        while blocks.len() >= 2 {
            let len = blocks.len();
            if blocks[len - 2].mean() > blocks[len - 1].mean() {
                if let (Some(right), Some(left)) = (blocks.pop(), blocks.last_mut()) {
                    left.end = right.end;
                    left.sum += right.sum;
                }
            } else {
                break;
            }
        }
    }

    // For bounded isotonic regression on z_i in [lo, hi - (n - 1) * min_sep],
    // clamping each unconstrained PAV block mean to [q_lo, q_hi] is exact L2-optimal.
    let q_bounds = bounds.map(|(lo, hi)| {
        let q_hi = (hi - ((n.saturating_sub(1)) as f64) * min_sep).max(lo);
        (lo, q_hi)
    });

    let mut out = vec![0.0; n];
    for b in blocks {
        let q = match q_bounds {
            Some((q_lo, q_hi)) => b.mean().clamp(q_lo, q_hi),
            None => b.mean(),
        };
        for (i, slot) in out.iter_mut().enumerate().take(b.end + 1).skip(b.start) {
            let mut val = q + (i as f64) * min_sep;
            if let Some((lo, hi)) = bounds {
                val = val.clamp(lo, hi);
            }
            *slot = val;
        }
    }
    out
}

/// Estimate horizontal minimum separation in data x-units from label font size and character count.
fn estimate_label_min_sep(x_span: f64, font_size: f64, max_chars: usize) -> f64 {
    let fs = sanitize_positive(font_size, 7.5);
    let chars = max_chars.max(2) as f64;
    let label_width_pt = (chars * 0.56 + 0.9) * fs;
    let frac = (label_width_pt / 420.0).clamp(0.025, 0.30);
    frac * x_span.abs().max(1e-9)
}

/// Shared elbow-leader peak callout emitter used by both [`apply_nmr_spectrum`] and [`apply_ir_spectrum`].
/// Returns `(deconflicted_xs, min_label_sep, extents)` where each extent is `(peak_x, label_x, outer_y)`.
#[allow(clippy::too_many_arguments)]
fn emit_peak_leader_callouts(
    ax: &mut AxesSpec,
    xs: &[f64],
    ys: &[f64],
    peak_indices: &[usize],
    labels: Vec<String>,
    min_dx: f64,
    eff_xmin: f64,
    eff_xmax: f64,
    y_span: f64,
    fs: f64,
    peak_label_h: f64,
    dir: f64,
    tip_frac: f64,
    peak_color: Color,
    zorder: i32,
) -> (Vec<f64>, f64, Vec<(f64, f64, f64)>) {
    let eff_x_span = (eff_xmax - eff_xmin).abs().max(1e-9);
    let peak_xs: Vec<f64> = peak_indices.iter().map(|&i| xs[i]).collect();
    let max_chars = labels.iter().map(|s| s.chars().count()).max().unwrap_or(4);
    let min_label_sep = estimate_label_min_sep(eff_x_span, fs, max_chars).max(min_dx);
    let placed_xs = deconflict_label_positions_bounded(&peak_xs, min_label_sep, eff_xmin, eff_xmax);

    let valign = if dir >= 0.0 {
        TextVAlign::Bottom
    } else {
        TextVAlign::Top
    };
    let mut leader_x = Vec::with_capacity(peak_indices.len() * 4);
    let mut leader_y = Vec::with_capacity(peak_indices.len() * 4);
    let mut extents = Vec::with_capacity(peak_indices.len());

    for ((&idx, &lbl_x), text) in peak_indices.iter().zip(placed_xs.iter()).zip(labels) {
        let px = xs[idx];
        let py = ys[idx];
        let y0 = py + dir * 0.02 * y_span;
        let y_elbow = py + dir * 0.065 * y_span;
        let y_tip = py + dir * tip_frac * y_span;
        let y_text = y_tip + dir * 0.015 * y_span;

        leader_x.extend_from_slice(&[px, px, lbl_x, f64::NAN]);
        leader_y.extend_from_slice(&[y0, y_elbow, y_tip, f64::NAN]);

        ax.annotations.push(make_annotation(
            text,
            (lbl_x, y_text),
            peak_color,
            fs,
            TextAlign::Center,
            valign,
            FontWeight::Normal,
            false,
        ));
        extents.push((px, lbl_x, y_text + dir * peak_label_h));
    }

    ax.series.push(make_line_series(
        leader_x,
        leader_y,
        peak_color,
        0.7,
        LineStyle::Solid,
        0.65,
        None,
        zorder,
    ));

    (placed_xs, min_label_sep, extents)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests;
