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
// 2. NMR Spectrum
// ---------------------------------------------------------------------------

/// An integration region `(lo_ppm, hi_ppm)` for an NMR spectrum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrIntegralRegion {
    /// Lower chemical shift bound in ppm.
    pub lo_ppm: f64,
    /// Upper chemical shift bound in ppm.
    pub hi_ppm: f64,
    /// Optional explicit label (e.g. `"3H"`). When `None`, formats the normalized numeric integral.
    pub label: Option<String>,
}

impl NmrIntegralRegion {
    /// Construct an integration region between two chemical shifts in ppm.
    pub fn new(lo_ppm: f64, hi_ppm: f64) -> Self {
        Self {
            lo_ppm,
            hi_ppm,
            label: None,
        }
    }

    /// Attach a custom integral annotation label (e.g. `"2H"`).
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        let s = label.into();
        if !s.trim().is_empty() {
            self.label = Some(s);
        }
        self
    }
}

/// J-coupling multiplet splitting tree specification placed above an NMR multiplet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrMultipletTree {
    /// Center chemical shift of the multiplet in ppm.
    pub center_ppm: f64,
    /// Coupling constants in Hz (e.g. `[7.1, 7.1, 7.1]` for a quartet, `[15.2, 6.8]` for a dd).
    pub couplings_hz: Vec<f64>,
    /// Spectrometer operating frequency in MHz (e.g. `400.0` or `500.0`).
    pub spectrometer_mhz: f64,
    /// Optional annotation above the splitting tree (e.g. `"q, J = 7.1 Hz"`).
    pub label: Option<String>,
}

impl NmrMultipletTree {
    /// Construct a J-coupling multiplet tree.
    pub fn new(center_ppm: f64, couplings_hz: Vec<f64>, spectrometer_mhz: f64) -> Self {
        Self {
            center_ppm,
            couplings_hz,
            spectrometer_mhz,
            label: None,
        }
    }

    /// Attach a label above the splitting tree root.
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        let s = label.into();
        if !s.trim().is_empty() {
            self.label = Some(s);
        }
        self
    }
}

/// Configuration for [`apply_nmr_spectrum`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrSpectrumConfig {
    /// Spectrum trace color (defaults to publication navy `#1b365d`).
    pub color: Option<Color>,
    /// Spectrum trace linewidth in pt (default `1.1`).
    pub linewidth: f64,
    /// Invert chemical-shift x-axis so high ppm is on the left (default `true`).
    pub invert_x: bool,
    /// Automatically pick and label prominent peaks (default `true`).
    pub auto_pick_peaks: bool,
    /// Minimum peak prominence in intensity units (`None` defaults to `0.05 * y_span`).
    pub peak_prominence: Option<f64>,
    /// Minimum horizontal spacing between picked peaks in ppm (`None` defaults to `0.02 * x_span`).
    pub peak_min_distance_ppm: Option<f64>,
    /// Maximum number of picked peak labels (default `12`).
    pub max_peaks: usize,
    /// Decimal places for peak ppm labels (default `2`).
    pub peak_label_decimals: usize,
    /// Font size in pt for peak ppm callouts (default `7.5`).
    pub peak_label_fontsize: f64,
    /// Color for peak callouts and leader lines (defaults to `theme.label_color`).
    pub peak_color: Option<Color>,
    /// Optional integration regions to draw as stepped cumulative curves.
    pub integrals: Vec<NmrIntegralRegion>,
    /// Optional reference raw area corresponding to `1.0` integral unit.
    /// When `None`, normalizes the smallest positive integral region to `1.0`.
    pub integral_reference_area: Option<f64>,
    /// Color for integration curves and integral labels (defaults to crimson `#c0392b`).
    pub integral_color: Option<Color>,
    /// Linewidth in pt for integration curves (default `1.2`).
    pub integral_linewidth: f64,
    /// Baseline elevation of integration curves as a fraction of `y_span` (default `0.08`).
    pub integral_y_offset_frac: f64,
    /// Maximum vertical rise of the largest integration curve as a fraction of `y_span` (default `0.30`).
    pub integral_height_frac: f64,
    /// Optional J-coupling multiplet trees drawn above specified multiplets.
    pub multiplets: Vec<NmrMultipletTree>,
    /// Color for J-coupling multiplet trees (defaults to steel blue `#2b6cb0`).
    pub multiplet_color: Option<Color>,
    /// Linewidth in pt for multiplet tree branches (default `0.9`).
    pub multiplet_linewidth: f64,
    /// Draw a subtle `y = 0` baseline reference line (default `true`).
    pub show_baseline: bool,
    /// Optional legend label for the spectrum line.
    pub label: Option<String>,
    /// Default x-axis label when `ax.config.xlabel` is `None`.
    pub xlabel: Option<String>,
    /// Default y-axis label when `ax.config.ylabel` is `None`.
    pub ylabel: Option<String>,
    /// Base z-order (default `4`).
    pub zorder: Option<i32>,
}

impl Default for NmrSpectrumConfig {
    fn default() -> Self {
        Self {
            color: None,
            linewidth: 1.1,
            invert_x: true,
            auto_pick_peaks: true,
            peak_prominence: None,
            peak_min_distance_ppm: None,
            max_peaks: 12,
            peak_label_decimals: 2,
            peak_label_fontsize: 7.5,
            peak_color: None,
            integrals: Vec::new(),
            integral_reference_area: None,
            integral_color: None,
            integral_linewidth: 1.2,
            integral_y_offset_frac: 0.08,
            integral_height_frac: 0.30,
            multiplets: Vec::new(),
            multiplet_color: None,
            multiplet_linewidth: 0.9,
            show_baseline: true,
            label: None,
            xlabel: Some("Chemical shift ($\\delta$, ppm)".to_string()),
            ylabel: Some("Intensity (arb. units)".to_string()),
            zorder: None,
        }
    }
}

/// Summary of analytical outputs computed by [`apply_nmr_spectrum`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NmrSpectrumResult {
    /// Original indices of detected peaks in the input `ppm` / `intensity` slices.
    pub peak_indices: Vec<usize>,
    /// Deconflicted x-positions (ppm) assigned to each peak label.
    pub peak_label_ppm: Vec<f64>,
    /// Computed integration results `(lo_ppm, hi_ppm, raw_area, normalized_value)`.
    pub integrals: Vec<(f64, f64, f64, f64)>,
}

/// Emit a publication-grade 1D NMR spectrum into `ax`.
///
/// Automatically inverts the chemical-shift x-axis (high ppm on left to 0 ppm on
/// right), plots the spectrum trace, optionally picks and labels prominent peaks
/// with deconflicted leader lines, overlays stepped cumulative integration curves
/// with normalized integral numbers, and draws optional J-coupling multiplet trees.
pub fn apply_nmr_spectrum(
    ax: &mut AxesSpec,
    ppm: &[f64],
    intensity: &[f64],
    cfg: &NmrSpectrumConfig,
    theme: &Theme,
) -> Result<NmrSpectrumResult, CoreError> {
    validate_same_len(
        "nmr_spectrum",
        "ppm",
        ppm.len(),
        "intensity",
        intensity.len(),
    )?;
    validate_positive_finite("nmr_spectrum linewidth", cfg.linewidth)?;
    validate_positive_finite("nmr_spectrum integral_linewidth", cfg.integral_linewidth)?;
    validate_positive_finite("nmr_spectrum multiplet_linewidth", cfg.multiplet_linewidth)?;

    ax.config.invert_x = cfg.invert_x;
    if ax.config.xlabel.is_none() {
        ax.config.xlabel = cfg.xlabel.clone();
    }
    if ax.config.ylabel.is_none() {
        ax.config.ylabel = cfg.ylabel.clone();
    }

    let Some((xmin, xmax, ymin, ymax)) = finite_bounds_xy(ppm, intensity) else {
        return Ok(NmrSpectrumResult {
            peak_indices: Vec::new(),
            peak_label_ppm: Vec::new(),
            integrals: Vec::new(),
        });
    };

    let x_span = (xmax - xmin).abs().max(1e-9);
    let y_span = (ymax - ymin).abs().max(1e-9);
    let base_z = cfg.zorder.unwrap_or(4);
    let spec_color = cfg.color.unwrap_or(DEFAULT_NMR_COLOR);
    let peak_color = cfg.peak_color.unwrap_or(theme.label_color);
    let integral_color = cfg.integral_color.unwrap_or(DEFAULT_INTEGRAL_COLOR);
    let multiplet_color = cfg.multiplet_color.unwrap_or(DEFAULT_MULTIPLET_COLOR);
    let fs = sanitize_positive(cfg.peak_label_fontsize, 7.5);

    // 1. Optional subtle y = 0 baseline.
    if cfg.show_baseline && ymin <= 0.05 * y_span {
        ax.patches.push(make_hline(
            0.0,
            theme.axes_edgecolor,
            0.6,
            LineStyle::Solid,
            0.45,
            base_z - 1,
        ));
    }

    // 2. Crisp spectrum line.
    ax.series.push(make_line_series(
        ppm.to_vec(),
        intensity.to_vec(),
        spec_color,
        cfg.linewidth,
        LineStyle::Solid,
        1.0,
        cfg.label.clone(),
        base_z,
    ));

    let (mut top_y, mut bottom_y) = (ymax, ymin);
    let (eff_xmin, eff_xmax) = effective_x_bounds(ax, xmin, xmax);
    let eff_x_span = (eff_xmax - eff_xmin).abs().max(1e-9);
    let peak_label_h = 0.075 * (fs / 7.5).clamp(0.7, 2.2) * y_span;

    // 3. Peak picking + 1D label deconfliction + leader lines.
    let mut peak_indices = Vec::new();
    let mut peak_label_ppm = Vec::new();
    let mut peak_label_extents: Vec<(f64, f64, f64)> = Vec::new();
    let mut used_peak_min_sep = estimate_label_min_sep(eff_x_span, fs, 4);
    if cfg.auto_pick_peaks && cfg.max_peaks > 0 {
        let prom = cfg
            .peak_prominence
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.05 * y_span);
        let min_dx = cfg
            .peak_min_distance_ppm
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.02 * x_span);
        peak_indices = pick_peaks(ppm, intensity, prom, min_dx, cfg.max_peaks);

        if !peak_indices.is_empty() {
            let prec = cfg.peak_label_decimals.min(6);
            let labels: Vec<String> = peak_indices
                .iter()
                .map(|&i| format!("{:.prec$}", ppm[i]))
                .collect();
            let (placed, sep, extents) = emit_peak_leader_callouts(
                ax,
                ppm,
                intensity,
                &peak_indices,
                labels,
                min_dx,
                eff_xmin,
                eff_xmax,
                y_span,
                fs,
                peak_label_h,
                1.0,
                0.115,
                peak_color,
                base_z + 1,
            );
            for &(_, _, y_top) in &extents {
                top_y = top_y.max(y_top + 0.015 * y_span);
            }
            peak_label_ppm = placed;
            used_peak_min_sep = sep;
            peak_label_extents = extents;
        }
    }

    // 4. Stepped cumulative integration curves over specified (lo_ppm, hi_ppm) regions.
    let mut integral_results = Vec::new();
    if !cfg.integrals.is_empty() {
        // Build finite points sorted by descending ppm (left-to-right on inverted NMR axis).
        let mut sorted_pts: Vec<(f64, f64)> = ppm
            .iter()
            .zip(intensity.iter())
            .filter(|(x, y)| x.is_finite() && y.is_finite())
            .map(|(&x, &y)| (x, y))
            .collect();
        sorted_pts.sort_by(|a, b| b.0.total_cmp(&a.0));

        struct RawIntegral {
            lo: f64,
            hi: f64,
            xs: Vec<f64>,
            cum: Vec<f64>,
            area: f64,
            label: Option<String>,
        }

        let mut computed: Vec<RawIntegral> = Vec::new();
        for reg in &cfg.integrals {
            if !reg.lo_ppm.is_finite() || !reg.hi_ppm.is_finite() {
                continue;
            }
            let (lo, hi) = if reg.lo_ppm <= reg.hi_ppm {
                (reg.lo_ppm, reg.hi_ppm)
            } else {
                (reg.hi_ppm, reg.lo_ppm)
            };
            if (hi - lo) <= 1e-12 {
                continue;
            }

            let region_pts: Vec<(f64, f64)> = sorted_pts
                .iter()
                .copied()
                .filter(|&(x, _)| x >= lo && x <= hi)
                .collect();
            if region_pts.len() < 2 {
                continue;
            }

            let mut xs = Vec::with_capacity(region_pts.len());
            let mut cum = Vec::with_capacity(region_pts.len());
            let mut acc = 0.0_f64;
            xs.push(region_pts[0].0);
            cum.push(0.0);
            for w in region_pts.windows(2) {
                let dx = (w[0].0 - w[1].0).abs();
                acc += 0.5 * (w[0].1 + w[1].1) * dx;
                xs.push(w[1].0);
                cum.push(acc);
            }
            let area = acc.abs();
            computed.push(RawIntegral {
                lo,
                hi,
                xs,
                cum,
                area,
                label: reg.label.clone(),
            });
        }

        if !computed.is_empty() {
            let max_area = computed
                .iter()
                .map(|r| r.area)
                .fold(0.0_f64, f64::max)
                .max(1e-12);
            let min_pos_area = computed
                .iter()
                .map(|r| r.area)
                .filter(|&a| a > 1e-12)
                .fold(f64::INFINITY, f64::min);
            let ref_area = cfg
                .integral_reference_area
                .filter(|&v| v.is_finite() && v > 0.0)
                .unwrap_or_else(|| {
                    if min_pos_area.is_finite() {
                        min_pos_area
                    } else {
                        max_area
                    }
                });

            let y_base = ymin.min(0.0) + cfg.integral_y_offset_frac.max(0.0) * y_span;
            let height_scale = (cfg.integral_height_frac.max(0.05) * y_span) / max_area;
            let tick_h = 0.018 * y_span;

            let mut int_x = Vec::new();
            let mut int_y = Vec::new();
            let mut label_y_bottom = ymin;

            for r in &computed {
                let norm_val = if ref_area > 0.0 {
                    r.area / ref_area
                } else {
                    0.0
                };
                integral_results.push((r.lo, r.hi, r.area, norm_val));

                // Start tick, stepped cumulative curve, and end tick.
                if let (Some(&x0), Some(&c0)) = (r.xs.first(), r.cum.first()) {
                    int_x.push(x0);
                    int_y.push(y_base + c0 * height_scale - tick_h);
                }
                for (&xv, &cv) in r.xs.iter().zip(r.cum.iter()) {
                    int_x.push(xv);
                    int_y.push(y_base + cv * height_scale);
                    top_y = top_y.max(y_base + cv * height_scale + 0.05 * y_span);
                }
                if let (Some(&x_last), Some(&c_last)) = (r.xs.last(), r.cum.last()) {
                    int_x.push(x_last);
                    int_y.push(y_base + c_last * height_scale + tick_h);
                }
                int_x.push(f64::NAN);
                int_y.push(f64::NAN);

                let text = r.label.clone().unwrap_or_else(|| format!("{norm_val:.2}"));
                let y_lbl = ymin.min(0.0) - 0.04 * y_span;
                label_y_bottom = label_y_bottom.min(y_lbl - 0.06 * y_span);
                ax.annotations.push(make_annotation(
                    text,
                    (0.5 * (r.lo + r.hi), y_lbl),
                    integral_color,
                    fs,
                    TextAlign::Center,
                    TextVAlign::Top,
                    FontWeight::Medium,
                    false,
                ));
            }

            bottom_y = bottom_y.min(label_y_bottom);
            ax.series.push(make_line_series(
                int_x,
                int_y,
                integral_color,
                cfg.integral_linewidth,
                LineStyle::Solid,
                0.92,
                Some("Integral".to_string()),
                base_z + 2,
            ));
        }
    }

    // 5. Optional J-coupling multiplet trees.
    if !cfg.multiplets.is_empty() {
        let mut tree_x = Vec::new();
        let mut tree_y = Vec::new();

        for mp in &cfg.multiplets {
            if !mp.center_ppm.is_finite()
                || !mp.spectrometer_mhz.is_finite()
                || mp.spectrometer_mhz <= 0.0
            {
                continue;
            }

            let couplings_ppm: Vec<f64> = mp
                .couplings_hz
                .iter()
                .copied()
                .filter(|&j| j.is_finite() && j > 0.0)
                .take(MAX_MULTIPLET_DEPTH)
                .map(|j| j / mp.spectrometer_mhz)
                .collect();

            let half_width_ppm: f64 = 0.5 * couplings_ppm.iter().sum::<f64>();
            let search_pad = (half_width_ppm * 1.5).max(0.015 * x_span);
            let local_max_y = ppm
                .iter()
                .zip(intensity.iter())
                .filter(|(x, y)| {
                    x.is_finite() && y.is_finite() && (*x - mp.center_ppm).abs() <= search_pad
                })
                .map(|(_, &y)| y)
                .fold(ymin, f64::max);

            let n_levels = couplings_ppm.len();
            let leaf_drop = 0.035 * y_span;
            let level_step = 0.065 * y_span;
            let base_tree_bottom = local_max_y + 0.14 * y_span;
            let peak_check_pad = (half_width_ppm + 0.6 * used_peak_min_sep).max(search_pad);
            let nearby_peak_top = peak_label_extents
                .iter()
                .filter(|&&(px, lx, _)| {
                    (px - mp.center_ppm).abs() <= peak_check_pad
                        || (lx - mp.center_ppm).abs() <= peak_check_pad
                })
                .map(|&(_, _, y_top)| y_top)
                .fold(f64::NEG_INFINITY, f64::max);
            let tree_bottom = if nearby_peak_top.is_finite() {
                base_tree_bottom.max(nearby_peak_top + leaf_drop + 0.025 * y_span)
            } else {
                base_tree_bottom
            };
            let tree_top = tree_bottom + (n_levels.max(1) as f64) * level_step;

            let mut nodes = vec![mp.center_ppm];
            if couplings_ppm.is_empty() {
                // Singlet stem
                tree_x.extend_from_slice(&[mp.center_ppm, mp.center_ppm, f64::NAN]);
                tree_y.extend_from_slice(&[tree_top, tree_bottom - leaf_drop, f64::NAN]);
            } else {
                for (lvl, &j_ppm) in couplings_ppm.iter().enumerate() {
                    let y_parent = tree_top - (lvl as f64) * level_step;
                    let y_child = y_parent - level_step;
                    let mut next_nodes = Vec::with_capacity(nodes.len() * 2);
                    for &cx in &nodes {
                        let left = cx - 0.5 * j_ppm;
                        let right = cx + 0.5 * j_ppm;
                        tree_x.extend_from_slice(&[left, cx, right, f64::NAN]);
                        tree_y.extend_from_slice(&[y_child, y_parent, y_child, f64::NAN]);
                        next_nodes.push(left);
                        next_nodes.push(right);
                    }
                    nodes = next_nodes;
                }
                // Short vertical drops at leaf positions down toward multiplet peaks.
                for &lx in &nodes {
                    tree_x.extend_from_slice(&[lx, lx, f64::NAN]);
                    tree_y.extend_from_slice(&[tree_bottom, tree_bottom - leaf_drop, f64::NAN]);
                }
            }

            if let Some(lbl) = trimmed_non_empty(mp.label.as_deref()) {
                let y_lbl = tree_top + 0.02 * y_span;
                ax.annotations.push(make_annotation(
                    lbl.to_string(),
                    (mp.center_ppm, y_lbl),
                    multiplet_color,
                    fs,
                    TextAlign::Center,
                    TextVAlign::Bottom,
                    FontWeight::Medium,
                    false,
                ));
                top_y = top_y.max(y_lbl + peak_label_h + 0.015 * y_span);
            } else {
                top_y = top_y.max(tree_top + 0.06 * y_span);
            }
        }

        if !tree_x.is_empty() {
            ax.series.push(make_line_series(
                tree_x,
                tree_y,
                multiplet_color,
                cfg.multiplet_linewidth,
                LineStyle::Solid,
                0.9,
                None,
                base_z + 3,
            ));
        }
    }

    if ax.config.ylim.is_none() {
        ax.config.ylim = Some((bottom_y - 0.04 * y_span, top_y + 0.04 * y_span));
    }

    Ok(NmrSpectrumResult {
        peak_indices,
        peak_label_ppm,
        integrals: integral_results,
    })
}

// ---------------------------------------------------------------------------
// 3. IR Spectrum
// ---------------------------------------------------------------------------

/// Vertical axis convention for infrared spectra.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum IrMode {
    /// Percent transmittance (`%T`, absorption troughs pointing down from ~100%).
    #[default]
    Transmittance,
    /// Absorbance (`A`, absorption peaks pointing up from ~0).
    Absorbance,
}

impl IrMode {
    /// Parse an IR mode from a human-friendly name (`"transmittance"`, `"%t"`, `"absorbance"`, `"a"`).
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "transmittance" | "t" | "%t" | "pct_t" | "percent_transmittance" => {
                Ok(Self::Transmittance)
            }
            "absorbance" | "a" | "abs" => Ok(Self::Absorbance),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid IR mode {other:?}; expected 'transmittance' or 'absorbance'"
            ))),
        }
    }
}

/// Diagnostic functional-group wavenumber band for IR shading.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IrBandRegion {
    /// Lower wavenumber bound in cm^-1.
    pub lo_cm1: f64,
    /// Upper wavenumber bound in cm^-1.
    pub hi_cm1: f64,
    /// Functional group label (e.g. `"O-H / N-H"`, `"C=O"`, `"Fingerprint"`).
    pub label: String,
    /// Optional fill color for the vertical band.
    pub color: Option<Color>,
}

impl IrBandRegion {
    /// Construct a functional-group region band.
    pub fn new(lo_cm1: f64, hi_cm1: f64, label: impl Into<String>, color: Option<Color>) -> Self {
        Self {
            lo_cm1,
            hi_cm1,
            label: label.into(),
            color,
        }
    }
}

/// Standard textbook IR functional-group regions (O-H / N-H, C-H, C=O, Fingerprint).
pub fn default_ir_functional_groups() -> Vec<IrBandRegion> {
    vec![
        IrBandRegion::new(3200.0, 3650.0, "O-H / N-H", Some(DEFAULT_IR_OH_COLOR)),
        IrBandRegion::new(2850.0, 3100.0, "C-H", Some(DEFAULT_IR_CH_COLOR)),
        IrBandRegion::new(1650.0, 1800.0, "C=O", Some(DEFAULT_IR_CO_COLOR)),
        IrBandRegion::new(
            400.0,
            1500.0,
            "Fingerprint",
            Some(DEFAULT_IR_FINGERPRINT_COLOR),
        ),
    ]
}

/// Configuration for [`apply_ir_spectrum`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IrSpectrumConfig {
    /// Transmittance (`%T`, downward peaks) or Absorbance (`A`, upward peaks).
    pub mode: IrMode,
    /// Spectrum trace color (defaults to deep slate `#1e3a5f`).
    pub color: Option<Color>,
    /// Spectrum trace linewidth in pt (default `1.2`).
    pub linewidth: f64,
    /// Invert wavenumber x-axis (`4000 -> 400 cm^-1`, default `true`).
    pub invert_x: bool,
    /// Shade diagnostic functional-group regions (default `true`).
    pub show_functional_groups: bool,
    /// Optional custom functional-group bands (`None` uses [`default_ir_functional_groups`]).
    pub functional_groups: Option<Vec<IrBandRegion>>,
    /// Opacity for functional-group vertical shading bands (default `0.13`).
    pub band_alpha: f32,
    /// Automatically pick and label prominent IR absorption bands (default `true`).
    pub auto_pick_peaks: bool,
    /// Minimum peak prominence (`None` defaults to `0.06 * y_span`).
    pub peak_prominence: Option<f64>,
    /// Minimum wavenumber spacing between labeled peaks (`None` defaults to `0.03 * x_span`).
    pub peak_min_distance_cm1: Option<f64>,
    /// Maximum number of labeled peaks (default `10`).
    pub max_peaks: usize,
    /// Font size in pt for peak wavenumber callouts (default `7.5`).
    pub peak_label_fontsize: f64,
    /// Color for peak wavenumber callouts and leader lines (defaults to `theme.label_color`).
    pub peak_color: Option<Color>,
    /// Optional legend label for the IR spectrum line.
    pub label: Option<String>,
    /// Default x-axis label when `ax.config.xlabel` is `None`.
    pub xlabel: Option<String>,
    /// Optional y-axis label override (`None` chooses `%T` or `A` from `mode`).
    pub ylabel: Option<String>,
    /// Base z-order (default `4`).
    pub zorder: Option<i32>,
}

impl Default for IrSpectrumConfig {
    fn default() -> Self {
        Self {
            mode: IrMode::Transmittance,
            color: None,
            linewidth: 1.2,
            invert_x: true,
            show_functional_groups: true,
            functional_groups: None,
            band_alpha: 0.13,
            auto_pick_peaks: true,
            peak_prominence: None,
            peak_min_distance_cm1: None,
            max_peaks: 10,
            peak_label_fontsize: 7.5,
            peak_color: None,
            label: None,
            xlabel: Some("Wavenumber ($\\tilde{\\nu}$, cm$^{-1}$)".to_string()),
            ylabel: None,
            zorder: None,
        }
    }
}

/// Summary of analytical outputs computed by [`apply_ir_spectrum`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IrSpectrumResult {
    /// Original indices of detected absorption bands in `wavenumber_cm1` / `response`.
    pub peak_indices: Vec<usize>,
    /// Deconflicted wavenumber label positions (cm^-1).
    pub peak_label_cm1: Vec<f64>,
}

/// Emit a publication-grade infrared spectrum into `ax`.
///
/// Supports transmittance (`%T`, downward absorption bands from 100%) and
/// absorbance (`A`, upward bands), inverts the wavenumber x-axis (`4000 -> 400 cm^-1`),
/// shades diagnostic functional-group regions (O-H, C-H, C=O, Fingerprint), and
/// annotates prominent band wavenumbers with deconflicted leader lines.
pub fn apply_ir_spectrum(
    ax: &mut AxesSpec,
    wavenumber_cm1: &[f64],
    response: &[f64],
    cfg: &IrSpectrumConfig,
    theme: &Theme,
) -> Result<IrSpectrumResult, CoreError> {
    validate_same_len(
        "ir_spectrum",
        "wavenumber",
        wavenumber_cm1.len(),
        "response",
        response.len(),
    )?;
    validate_positive_finite("ir_spectrum linewidth", cfg.linewidth)?;

    ax.config.invert_x = cfg.invert_x;
    if ax.config.xlabel.is_none() {
        ax.config.xlabel = cfg.xlabel.clone();
    }
    if ax.config.ylabel.is_none() {
        ax.config.ylabel = cfg.ylabel.clone().or_else(|| {
            Some(match cfg.mode {
                IrMode::Transmittance => "Transmittance ($T$, %)".to_string(),
                IrMode::Absorbance => "Absorbance ($A$)".to_string(),
            })
        });
    }

    let Some((xmin, xmax, ymin, ymax)) = finite_bounds_xy(wavenumber_cm1, response) else {
        return Ok(IrSpectrumResult {
            peak_indices: Vec::new(),
            peak_label_cm1: Vec::new(),
        });
    };

    let x_span = (xmax - xmin).abs().max(1e-9);
    let y_span = (ymax - ymin).abs().max(1e-9);
    let base_z = cfg.zorder.unwrap_or(4);
    let spec_color = cfg.color.unwrap_or(DEFAULT_IR_COLOR);
    let peak_color = cfg.peak_color.unwrap_or(theme.label_color);
    let fs = sanitize_positive(cfg.peak_label_fontsize, 7.5);

    let (eff_xmin, eff_xmax) = effective_x_bounds(ax, xmin, xmax);
    let eff_x_span = (eff_xmax - eff_xmin).abs().max(1e-9);
    let peak_label_h = 0.075 * (fs / 7.5).clamp(0.7, 2.2) * y_span;

    let (mut y_lo, mut y_hi) = match cfg.mode {
        IrMode::Transmittance => (
            (ymin - 0.18 * y_span).min(ymin),
            ymax.max(100.0) + 0.12 * y_span,
        ),
        IrMode::Absorbance => (ymin.min(0.0) - 0.04 * y_span, ymax + 0.22 * y_span),
    };

    // 1. Functional-group region band shading (annotations emitted after peak layout).
    struct PendingIrBandLabel {
        mid_x: f64,
        label: String,
        color: Color,
    }
    let mut pending_band_labels: Vec<PendingIrBandLabel> = Vec::new();
    if cfg.show_functional_groups {
        let bands = cfg
            .functional_groups
            .clone()
            .unwrap_or_else(default_ir_functional_groups);
        let alpha = cfg.band_alpha.clamp(0.0, 1.0);

        for (i, band) in bands.into_iter().enumerate() {
            if !band.lo_cm1.is_finite() || !band.hi_cm1.is_finite() {
                continue;
            }
            let (lo, hi) = (band.lo_cm1.min(band.hi_cm1), band.lo_cm1.max(band.hi_cm1));
            let (vis_lo, vis_hi) = (lo.max(xmin), hi.min(xmax));
            if vis_hi <= vis_lo {
                continue;
            }
            let band_color = band.color.unwrap_or_else(|| theme.cycle.color_at(i));

            ax.patches.push(PatchSpec::VSpan {
                xmin: vis_lo,
                xmax: vis_hi,
                ymin_frac: 0.0,
                ymax_frac: 1.0,
                color: band_color,
                alpha,
                edgecolor: None,
                label: None,
                hatch: HatchPattern::None,
                linewidth: None,
                zorder: Some(base_z - 2),
            });

            if !band.label.trim().is_empty() {
                pending_band_labels.push(PendingIrBandLabel {
                    mid_x: 0.5 * (vis_lo + vis_hi),
                    label: band.label,
                    color: band_color,
                });
            }
        }
    }

    // 2. Crisp IR spectrum line.
    ax.series.push(make_line_series(
        wavenumber_cm1.to_vec(),
        response.to_vec(),
        spec_color,
        cfg.linewidth,
        LineStyle::Solid,
        1.0,
        cfg.label.clone(),
        base_z,
    ));

    // 3. Peak picking (inverted for Transmittance troughs) + deconflicted wavenumber callouts.
    let mut peak_indices = Vec::new();
    let mut peak_label_cm1 = Vec::new();
    let mut max_abs_peak_top = ymax;
    if cfg.auto_pick_peaks && cfg.max_peaks > 0 {
        let prom = cfg
            .peak_prominence
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.06 * y_span);
        let min_dx = cfg
            .peak_min_distance_cm1
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.03 * x_span);

        peak_indices = match cfg.mode {
            IrMode::Transmittance => {
                let inverted: Vec<f64> = response
                    .iter()
                    .map(|&v| if v.is_finite() { -v } else { f64::NAN })
                    .collect();
                pick_peaks(wavenumber_cm1, &inverted, prom, min_dx, cfg.max_peaks)
            }
            IrMode::Absorbance => pick_peaks(wavenumber_cm1, response, prom, min_dx, cfg.max_peaks),
        };

        if !peak_indices.is_empty() {
            let labels: Vec<String> = peak_indices
                .iter()
                .map(|&i| format!("{:.0}", wavenumber_cm1[i]))
                .collect();
            let dir = match cfg.mode {
                IrMode::Transmittance => -1.0,
                IrMode::Absorbance => 1.0,
            };
            let (placed, _, extents) = emit_peak_leader_callouts(
                ax,
                wavenumber_cm1,
                response,
                &peak_indices,
                labels,
                min_dx,
                eff_xmin,
                eff_xmax,
                y_span,
                fs,
                peak_label_h,
                dir,
                0.11,
                peak_color,
                base_z + 1,
            );
            peak_label_cm1 = placed;
            for &(_, _, outer_y) in &extents {
                match cfg.mode {
                    IrMode::Transmittance => y_lo = y_lo.min(outer_y - 0.015 * y_span),
                    IrMode::Absorbance => {
                        max_abs_peak_top = max_abs_peak_top.max(outer_y);
                        y_hi = y_hi.max(outer_y + 0.02 * y_span);
                    }
                }
            }
        }
    }

    // 4. Deconflicted functional-group band labels.
    if !pending_band_labels.is_empty() {
        pending_band_labels.sort_by(|a, b| a.mid_x.total_cmp(&b.mid_x));
        let band_fs = (fs - 0.5).max(6.5);
        let band_label_h = 0.075 * (band_fs / 7.5).clamp(0.7, 2.2) * y_span;
        let max_band_chars = pending_band_labels
            .iter()
            .map(|b| b.label.chars().count())
            .max()
            .unwrap_or(4);
        let band_min_sep = estimate_label_min_sep(eff_x_span, band_fs, max_band_chars);
        let raw_xs: Vec<f64> = pending_band_labels.iter().map(|b| b.mid_x).collect();
        let placed_xs =
            deconflict_label_positions_bounded(&raw_xs, band_min_sep, eff_xmin, eff_xmax);
        let needs_stagger = pending_band_labels.len() > 1
            && placed_xs
                .windows(2)
                .any(|w| w[1] - w[0] < band_min_sep * 0.95);
        let n_rows = if needs_stagger { 2.0 } else { 1.0 };

        if matches!(cfg.mode, IrMode::Absorbance) {
            y_hi = y_hi.max(max_abs_peak_top + n_rows * band_label_h + 0.06 * y_span);
        } else if needs_stagger {
            y_hi = y_hi.max(ymax.max(100.0) + 0.12 * y_span + band_label_h);
        }

        let band_label_y = y_hi - 0.02 * (y_hi - y_lo);
        for (idx, (band, &lx)) in pending_band_labels
            .into_iter()
            .zip(placed_xs.iter())
            .enumerate()
        {
            let row_offset = if needs_stagger {
                ((idx % 2) as f64) * (band_label_h * 1.15)
            } else {
                0.0
            };
            ax.annotations.push(make_annotation(
                band.label,
                (lx, band_label_y - row_offset),
                band.color,
                band_fs,
                TextAlign::Center,
                TextVAlign::Top,
                FontWeight::Medium,
                false,
            ));
        }
    }

    if ax.config.ylim.is_none() {
        ax.config.ylim = Some((y_lo, y_hi));
    }

    Ok(IrSpectrumResult {
        peak_indices,
        peak_label_cm1,
    })
}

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

fn max_positive_finite(mz: &[f64], intensity: &[f64]) -> f64 {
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

/// Configuration for [`apply_ms_mirror`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MsMirrorConfig {
    /// Peak matching tolerance in Daltons / `m/z` units (default `0.02`).
    pub mz_tolerance: f64,
    /// Stick color for matched query peaks pointing UP (defaults to `#1f77b4`).
    pub query_matched_color: Option<Color>,
    /// Muted stick color for unmatched query peaks (defaults to `#98b2c6`).
    pub query_unmatched_color: Option<Color>,
    /// Stick color for matched reference peaks pointing DOWN (defaults to `#d62728`).
    pub ref_matched_color: Option<Color>,
    /// Muted stick color for unmatched reference peaks (defaults to `#d8a3a3`).
    pub ref_unmatched_color: Option<Color>,
    /// Linewidth in pt for matched peak sticks (default `1.6`).
    pub matched_linewidth: f64,
    /// Linewidth in pt for unmatched peak sticks (default `1.0`).
    pub unmatched_linewidth: f64,
    /// Opacity for unmatched peak sticks (default `0.55`).
    pub unmatched_alpha: f32,
    /// Display the cosine similarity badge in the top-right corner (default `true`).
    pub show_cosine_badge: bool,
    /// Annotate prominent peak `m/z` values on both query and reference halves (default `true`).
    pub show_peak_labels: bool,
    /// Maximum number of `m/z` labels per half (default `8`).
    pub max_labels_per_side: usize,
    /// Minimum normalized relative intensity (`0..=100`) required for peak labeling (default `10.0`).
    pub min_label_rel_intensity: f64,
    /// Decimal places for `m/z` peak labels (default `2`).
    pub peak_label_decimals: usize,
    /// Font size in pt for peak and badge annotations (default `7.5`).
    pub peak_label_fontsize: f64,
    /// Optional neutral-loss / `m/z` delta callout arrows.
    pub neutral_losses: Vec<MsNeutralLoss>,
    /// Color for neutral-loss callout arrows and delta text (defaults to `#b86b00`).
    pub neutral_loss_color: Option<Color>,
    /// Legend label for matched query sticks.
    pub query_label: Option<String>,
    /// Legend label for matched reference sticks.
    pub ref_label: Option<String>,
    /// Legend label for unmatched sticks.
    pub unmatched_label: Option<String>,
    /// Default x-axis label when `ax.config.xlabel` is `None`.
    pub xlabel: Option<String>,
    /// Default y-axis label when `ax.config.ylabel` is `None`.
    pub ylabel: Option<String>,
    /// Base z-order (default `4`).
    pub zorder: Option<i32>,
}

impl Default for MsMirrorConfig {
    fn default() -> Self {
        Self {
            mz_tolerance: 0.02,
            query_matched_color: None,
            query_unmatched_color: None,
            ref_matched_color: None,
            ref_unmatched_color: None,
            matched_linewidth: 1.6,
            unmatched_linewidth: 1.0,
            unmatched_alpha: 0.55,
            show_cosine_badge: true,
            show_peak_labels: true,
            max_labels_per_side: 8,
            min_label_rel_intensity: 10.0,
            peak_label_decimals: 2,
            peak_label_fontsize: 7.5,
            neutral_losses: Vec::new(),
            neutral_loss_color: None,
            query_label: Some("Query (matched)".to_string()),
            ref_label: Some("Reference (matched)".to_string()),
            unmatched_label: Some("Unmatched".to_string()),
            xlabel: Some("Mass-to-charge ratio ($m/z$)".to_string()),
            ylabel: Some("Relative intensity (%)".to_string()),
            zorder: None,
        }
    }
}

/// Summary of analytical outputs computed by [`apply_ms_mirror`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MsMirrorResult {
    /// Exact spectral cosine similarity in `[0.0, 1.0]`.
    pub cosine_similarity: f64,
    /// Matched peak pairs within `mz_tolerance`.
    pub matched_peaks: Vec<MsPeakMatch>,
    /// Number of finite positive query peaks plotted.
    pub n_query_peaks: usize,
    /// Number of finite positive reference peaks plotted.
    pub n_ref_peaks: usize,
}

struct MsSideSticks {
    match_x: Vec<f64>,
    match_y: Vec<f64>,
    unmatch_x: Vec<f64>,
    unmatch_y: Vec<f64>,
    norm_peaks: Vec<(f64, f64, bool)>,
}

fn build_ms_side_sticks(
    mz: &[f64],
    intensity: &[f64],
    matched_peaks: &[MsPeakMatch],
    is_query: bool,
    mz_bounds: &mut (f64, f64),
) -> MsSideSticks {
    let mut is_matched = vec![false; mz.len()];
    for m in matched_peaks {
        let (idx, target_mz) = if is_query {
            (m.query_idx, m.query_mz)
        } else {
            (m.ref_idx, m.ref_mz)
        };
        is_matched[idx] = true;
        for (i, &mv) in mz.iter().enumerate() {
            if mv == target_mz && intensity[i].is_finite() && intensity[i] > 0.0 {
                is_matched[i] = true;
            }
        }
    }

    let mut out = MsSideSticks {
        match_x: Vec::new(),
        match_y: Vec::new(),
        unmatch_x: Vec::new(),
        unmatch_y: Vec::new(),
        norm_peaks: Vec::new(),
    };
    let max_int = max_positive_finite(mz, intensity);
    if max_int <= 0.0 {
        return out;
    }
    let sign = if is_query { 1.0 } else { -1.0 };
    for i in 0..mz.len() {
        let (m, y) = (mz[i], intensity[i]);
        if !m.is_finite() || !y.is_finite() || y <= 0.0 {
            continue;
        }
        let rel = 100.0 * (y / max_int);
        mz_bounds.0 = mz_bounds.0.min(m);
        mz_bounds.1 = mz_bounds.1.max(m);
        out.norm_peaks.push((m, rel, is_matched[i]));
        let (sx, sy) = if is_matched[i] {
            (&mut out.match_x, &mut out.match_y)
        } else {
            (&mut out.unmatch_x, &mut out.unmatch_y)
        };
        sx.extend_from_slice(&[m, m, f64::NAN]);
        sy.extend_from_slice(&[0.0, sign * rel, f64::NAN]);
    }
    out
}

/// Emit an MS/MS mirror (butterfly) stick spectrum comparing a query spectrum
/// (pointing UP, `+0..100%`) against a reference library spectrum (pointing DOWN,
/// `-100..0%`).
pub fn apply_ms_mirror(
    ax: &mut AxesSpec,
    query_mz: &[f64],
    query_int: &[f64],
    ref_mz: &[f64],
    ref_int: &[f64],
    cfg: &MsMirrorConfig,
    theme: &Theme,
) -> Result<MsMirrorResult, CoreError> {
    validate_same_len(
        "ms_mirror",
        "query_mz",
        query_mz.len(),
        "query_int",
        query_int.len(),
    )?;
    validate_same_len(
        "ms_mirror",
        "ref_mz",
        ref_mz.len(),
        "ref_int",
        ref_int.len(),
    )?;
    validate_non_negative_finite("ms_mirror mz_tolerance", cfg.mz_tolerance)?;
    validate_positive_finite("ms_mirror matched_linewidth", cfg.matched_linewidth)?;
    validate_positive_finite("ms_mirror unmatched_linewidth", cfg.unmatched_linewidth)?;

    if ax.config.xlabel.is_none() {
        ax.config.xlabel = cfg.xlabel.clone();
    }
    if ax.config.ylabel.is_none() {
        ax.config.ylabel = cfg.ylabel.clone();
    }

    let base_z = cfg.zorder.unwrap_or(4);
    let q_match_col = cfg.query_matched_color.unwrap_or(DEFAULT_MS_QUERY_MATCHED);
    let q_unmatch_col = cfg
        .query_unmatched_color
        .unwrap_or(DEFAULT_MS_QUERY_UNMATCHED);
    let r_match_col = cfg.ref_matched_color.unwrap_or(DEFAULT_MS_REF_MATCHED);
    let r_unmatch_col = cfg.ref_unmatched_color.unwrap_or(DEFAULT_MS_REF_UNMATCHED);
    let nl_col = cfg.neutral_loss_color.unwrap_or(DEFAULT_NEUTRAL_LOSS_COLOR);
    let fs = sanitize_positive(cfg.peak_label_fontsize, 7.5);

    let (cosine, matched_peaks) =
        ms_cosine_similarity(query_mz, query_int, ref_mz, ref_int, cfg.mz_tolerance);

    let mut mz_bounds = (f64::INFINITY, f64::NEG_INFINITY);
    let q_sticks = build_ms_side_sticks(query_mz, query_int, &matched_peaks, true, &mut mz_bounds);
    let r_sticks = build_ms_side_sticks(ref_mz, ref_int, &matched_peaks, false, &mut mz_bounds);
    let (mz_min, mz_max) = mz_bounds;

    // 1. Central mirror baseline (y = 0).
    ax.patches.push(make_hline(
        0.0,
        theme.axes_edgecolor,
        0.9,
        LineStyle::Solid,
        0.85,
        base_z + 2,
    ));

    // 2. Unmatched sticks first (muted, lower zorder), then matched sticks on top.
    let mut unmatch_lbl = cfg.unmatched_label.clone();
    for (sx, sy, col) in [
        (q_sticks.unmatch_x, q_sticks.unmatch_y, q_unmatch_col),
        (r_sticks.unmatch_x, r_sticks.unmatch_y, r_unmatch_col),
    ] {
        if !sx.is_empty() {
            ax.series.push(make_line_series(
                sx,
                sy,
                col,
                cfg.unmatched_linewidth,
                LineStyle::Solid,
                cfg.unmatched_alpha,
                unmatch_lbl.take(),
                base_z,
            ));
        }
    }
    for (sx, sy, col, lbl) in [
        (
            q_sticks.match_x,
            q_sticks.match_y,
            q_match_col,
            cfg.query_label.clone(),
        ),
        (
            r_sticks.match_x,
            r_sticks.match_y,
            r_match_col,
            cfg.ref_label.clone(),
        ),
    ] {
        if !sx.is_empty() {
            ax.series.push(make_line_series(
                sx,
                sy,
                col,
                cfg.matched_linewidth,
                LineStyle::Solid,
                1.0,
                lbl,
                base_z + 1,
            ));
        }
    }
    let (q_norm_peaks, r_norm_peaks) = (q_sticks.norm_peaks, r_sticks.norm_peaks);

    let (eff_xmin, eff_xmax) = if mz_min.is_finite() && mz_max.is_finite() {
        effective_x_bounds(ax, mz_min, mz_max)
    } else if let Some((x0, x1)) = ax.config.xlim
        && x0.is_finite()
        && x1.is_finite()
    {
        (x0.min(x1), x0.max(x1))
    } else {
        (0.0, 100.0)
    };
    let mz_span = (eff_xmax - eff_xmin).abs().max(1.0);
    let label_h = 10.5 * (fs / 7.5).clamp(0.7, 2.5);
    let right_zone_x = eff_xmin + 0.48 * mz_span;

    // 3. 2D height- and stick-aware top m/z peak labels on both query (+) and reference (-) halves.
    let mut q_label_extents = MsSideLabelExtents::default();
    let mut r_label_extents = MsSideLabelExtents::default();
    if cfg.show_peak_labels && cfg.max_labels_per_side > 0 {
        let min_rel = if cfg.min_label_rel_intensity.is_finite() {
            cfg.min_label_rel_intensity.max(0.0)
        } else {
            10.0
        };
        let prec = cfg.peak_label_decimals.min(4);

        q_label_extents = emit_ms_side_labels(
            ax,
            &q_norm_peaks,
            true,
            min_rel,
            cfg.max_labels_per_side,
            eff_xmin,
            eff_xmax,
            right_zone_x,
            prec,
            fs,
            q_match_col,
            theme.label_color,
            base_z + 3,
        );
        r_label_extents = emit_ms_side_labels(
            ax,
            &r_norm_peaks,
            false,
            min_rel,
            cfg.max_labels_per_side,
            eff_xmin,
            eff_xmax,
            right_zone_x,
            prec,
            fs,
            r_match_col,
            theme.label_color,
            base_z + 3,
        );
    }

    // Track highest content in the upper-right badge zone so the cosine badge stays collision-free.
    let mut right_zone_top = q_label_extents.right_zone_max_y_top;
    for &(m, rel, _) in &q_norm_peaks {
        if m >= right_zone_x {
            right_zone_top = right_zone_top.max(rel + 4.0);
        }
    }

    // 4. Optional neutral-loss / m/z delta callout arrows, placed strictly above peak labels.
    let mut y_bound = 122.0_f64
        .max(q_label_extents.max_y_top + 8.0)
        .max(r_label_extents.max_y_top + 8.0);
    if !cfg.neutral_losses.is_empty() {
        let mut guide_x = Vec::new();
        let mut guide_y = Vec::new();
        let mut q_tier = 0usize;
        let mut r_tier = 0usize;
        let nl_tier_step = (14.0 * (fs / 7.5).clamp(0.8, 2.2)).max(14.0);
        let q_nl_base = if q_label_extents.max_y_top > 0.0 {
            (q_label_extents.max_y_top + 7.5).max(118.0)
        } else {
            110.0
        };
        let r_nl_base = if r_label_extents.max_y_top > 0.0 {
            (r_label_extents.max_y_top + 7.5).max(118.0)
        } else {
            110.0
        };

        for nl in &cfg.neutral_losses {
            if !nl.from_mz.is_finite() || !nl.to_mz.is_finite() {
                continue;
            }
            let delta = (nl.from_mz - nl.to_mz).abs();
            if delta <= 1e-9 {
                continue;
            }
            let (tier, sign, base) = if nl.on_query {
                let t = q_tier;
                q_tier += 1;
                (t, 1.0_f64, q_nl_base)
            } else {
                let t = r_tier;
                r_tier += 1;
                (t, -1.0_f64, r_nl_base)
            };

            let y_arrow = sign * (base + (tier as f64) * nl_tier_step);
            let nl_text_top = y_arrow.abs() + 3.0 + label_h;
            y_bound = y_bound.max(nl_text_top + 6.0);
            if nl.on_query && nl.from_mz.max(nl.to_mz) >= right_zone_x {
                right_zone_top = right_zone_top.max(nl_text_top);
            }

            // Dotted vertical drop-guides down to matching peak tips (or baseline).
            let peaks = if nl.on_query {
                &q_norm_peaks
            } else {
                &r_norm_peaks
            };
            let h_from = nearest_peak_height(peaks, nl.from_mz, cfg.mz_tolerance.max(0.5)) * sign;
            let h_to = nearest_peak_height(peaks, nl.to_mz, cfg.mz_tolerance.max(0.5)) * sign;

            guide_x.extend_from_slice(&[
                nl.from_mz,
                nl.from_mz,
                f64::NAN,
                nl.to_mz,
                nl.to_mz,
                f64::NAN,
            ]);
            guide_y.extend_from_slice(&[h_from, y_arrow, f64::NAN, h_to, y_arrow, f64::NAN]);

            ax.patches.push(make_arrow(
                (nl.to_mz, y_arrow),
                (nl.from_mz, y_arrow),
                nl_col,
                1.0,
                5.0,
                3.6,
            ));

            let text = nl
                .label
                .clone()
                .unwrap_or_else(|| format!("-{delta:.2} Da"));
            ax.annotations.push(make_annotation(
                text,
                (0.5 * (nl.from_mz + nl.to_mz), y_arrow + sign * 3.0),
                nl_col,
                fs,
                TextAlign::Center,
                if nl.on_query {
                    TextVAlign::Bottom
                } else {
                    TextVAlign::Top
                },
                FontWeight::Medium,
                false,
            ));
        }

        if !guide_x.is_empty() {
            ax.series.push(make_line_series(
                guide_x,
                guide_y,
                nl_col,
                0.7,
                LineStyle::Dotted,
                0.7,
                None,
                base_z + 2,
            ));
        }
    }

    // 5. Cosine similarity badge in the upper-right corner, reserving vertical headroom.
    if cfg.show_cosine_badge {
        let badge_fs = (fs + 0.5).max(8.0);
        let badge_height_frac = (0.095 * (badge_fs / 8.0).clamp(0.8, 2.0)).min(0.22);
        let badge_bottom_frac = (0.95 - badge_height_frac - 0.02).max(0.65);
        let denom_frac = (2.0 * badge_bottom_frac - 1.0).max(0.30);
        if right_zone_top > 0.0 {
            y_bound = y_bound.max(right_zone_top / denom_frac);
        }

        let badge_text = format!("Cosine = {cosine:.3} ({} matched)", matched_peaks.len());
        let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
        let mut badge = make_annotation(
            badge_text,
            (0.97, 0.95),
            theme.label_color,
            badge_fs,
            TextAlign::Right,
            TextVAlign::Top,
            FontWeight::Medium,
            true,
        );
        badge.bbox_facecolor = Some(Color::rgba(bg.r, bg.g, bg.b, 0.88));
        badge.bbox_edgecolor = Some(theme.axes_edgecolor);
        badge.bbox_pad = 3.5;
        ax.annotations.push(badge);
    }

    // 6. Symmetric mirror y-limits and intuitive positive percentage tick labels.
    if ax.config.ylim.is_none() {
        ax.config.ylim = Some((-y_bound, y_bound));
    }
    if ax.config.yticks.is_none() && ax.config.yticklabels.is_none() {
        ax.config.yticks = Some(vec![-100.0, -50.0, 0.0, 50.0, 100.0]);
        ax.config.yticklabels = Some(vec![
            "100".to_string(),
            "50".to_string(),
            "0".to_string(),
            "50".to_string(),
            "100".to_string(),
        ]);
    }

    Ok(MsMirrorResult {
        cosine_similarity: cosine,
        matched_peaks,
        n_query_peaks: q_norm_peaks.len(),
        n_ref_peaks: r_norm_peaks.len(),
    })
}

fn nearest_peak_height(peaks: &[(f64, f64, bool)], target_mz: f64, tol: f64) -> f64 {
    let mut best_err = f64::INFINITY;
    let mut best_h = 0.0;
    for &(m, rel, _) in peaks {
        let err = (m - target_mz).abs();
        if err <= tol && err < best_err {
            best_err = err;
            best_h = rel;
        }
    }
    best_h
}

#[derive(Debug, Clone, Copy, Default)]
struct MsSideLabelExtents {
    max_y_top: f64,
    right_zone_max_y_top: f64,
}

#[allow(clippy::too_many_arguments)]
fn emit_ms_side_labels(
    ax: &mut AxesSpec,
    peaks: &[(f64, f64, bool)],
    is_query: bool,
    min_rel: f64,
    max_labels: usize,
    x_min: f64,
    x_max: f64,
    right_zone_x: f64,
    prec: usize,
    font_size: f64,
    matched_color: Color,
    fallback_color: Color,
    zorder: i32,
) -> MsSideLabelExtents {
    let mut chosen: Vec<(f64, f64, bool)> = peaks
        .iter()
        .copied()
        .filter(|&(_, rel, _)| rel >= min_rel)
        .collect();
    if chosen.is_empty() {
        return MsSideLabelExtents::default();
    }
    // Place tallest peaks first so base peaks anchor directly above their own sticks.
    chosen.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.total_cmp(&b.0)));
    chosen.truncate(max_labels);

    let labels: Vec<String> = chosen
        .iter()
        .map(|&(mz, _, _)| format!("{mz:.prec$}"))
        .collect();
    let mz_span = (x_max - x_min).abs().max(1.0);
    let max_chars = labels.iter().map(|s| s.chars().count()).max().unwrap_or(5);
    let box_w = estimate_label_min_sep(mz_span, font_size, max_chars);
    let box_h = 10.5 * (font_size / 7.5).clamp(0.7, 2.5);
    let stick_pad = 0.008 * mz_span;
    let x_pad = 0.04 * box_w;
    let y_pad = 1.8_f64;

    // Placed label boxes in unsigned vertical coordinates: (x_lo, x_hi, y_lo, y_hi).
    let mut placed_boxes: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(chosen.len());
    let mut placements: Vec<(f64, f64, bool, String, f64, f64)> = Vec::with_capacity(chosen.len());

    let collides = |lx: f64, y_lo: f64, boxes: &[(f64, f64, f64, f64)], peak_mz: f64| -> bool {
        let bx_lo = lx - 0.5 * box_w;
        let bx_hi = lx + 0.5 * box_w;
        let by_hi = y_lo + box_h;
        for &(ox_lo, ox_hi, oy_lo, oy_hi) in boxes {
            if bx_lo < ox_hi && bx_hi > ox_lo && y_lo < oy_hi && by_hi > oy_lo {
                return true;
            }
        }
        // Avoid colliding with taller adjacent sticks (skip the peak's own stick).
        for &(sm, srel, _) in peaks {
            if (sm - peak_mz).abs() <= 1e-9 {
                continue;
            }
            if sm >= bx_lo - stick_pad && sm <= bx_hi + stick_pad && y_lo < srel + 1.5 {
                return true;
            }
        }
        false
    };

    for (&(mz, rel, matched), text) in chosen.iter().zip(labels) {
        let ideal_x = mz.clamp(x_min, x_max);
        let ideal_y = rel + 5.0;

        let (best_x, best_y) = if !collides(ideal_x, ideal_y, &placed_boxes, mz) {
            (ideal_x, ideal_y)
        } else {
            let mut cand_xs: Vec<f64> = vec![ideal_x];
            for &mult in &[0.35, 0.7, 1.05, 1.4, 1.85, 2.3] {
                cand_xs.push((mz + mult * box_w).clamp(x_min, x_max));
                cand_xs.push((mz - mult * box_w).clamp(x_min, x_max));
            }
            // Add exact clearance x-positions just outside colliding boxes and tall sticks.
            for &(ox_lo, ox_hi, oy_lo, oy_hi) in &placed_boxes {
                if ideal_y < oy_hi && (ideal_y + box_h) > oy_lo {
                    cand_xs.push((ox_hi + 0.5 * box_w + x_pad).clamp(x_min, x_max));
                    cand_xs.push((ox_lo - 0.5 * box_w - x_pad).clamp(x_min, x_max));
                }
            }
            for &(sm, srel, _) in peaks {
                if (sm - mz).abs() > 1e-9 && ideal_y < srel + 1.5 && (sm - mz).abs() <= 1.6 * box_w
                {
                    cand_xs.push((sm + 0.5 * box_w + stick_pad + x_pad).clamp(x_min, x_max));
                    cand_xs.push((sm - 0.5 * box_w - stick_pad - x_pad).clamp(x_min, x_max));
                }
            }

            let mut cand_ys: Vec<f64> = vec![ideal_y, ideal_y + box_h + y_pad];
            for &(_, _, _, oy_hi) in &placed_boxes {
                if oy_hi + y_pad >= ideal_y {
                    cand_ys.push(oy_hi + y_pad);
                }
            }
            for &(sm, srel, _) in peaks {
                if (sm - mz).abs() <= 1.2 * box_w && srel + 3.0 >= ideal_y {
                    cand_ys.push(srel + 3.0);
                }
            }

            let mut best: Option<(f64, f64, f64)> = None; // (cost, x, y)
            for &cy in &cand_ys {
                for &cx in &cand_xs {
                    if collides(cx, cy, &placed_boxes, mz) {
                        continue;
                    }
                    let dx = (cx - mz) / box_w;
                    let dy = (cy - ideal_y) / box_h;
                    let cost = dx * dx + 1.5 * dy * dy;
                    let is_better = match best {
                        None => true,
                        Some((bc, bx, by)) => cost
                            .total_cmp(&bc)
                            .then_with(|| cy.total_cmp(&by))
                            .then_with(|| (cx - mz).abs().total_cmp(&(bx - mz).abs()))
                            .is_lt(),
                    };
                    if is_better {
                        best = Some((cost, cx, cy));
                    }
                }
            }

            match best {
                Some((_, cx, cy)) => (cx, cy),
                None => {
                    // Guaranteed collision-free fallback above all sticks and placed boxes.
                    let max_box_top = placed_boxes
                        .iter()
                        .map(|&(_, _, _, oy_hi)| oy_hi)
                        .fold(ideal_y, f64::max);
                    let max_stick = peaks
                        .iter()
                        .map(|&(_, srel, _)| srel + 3.0)
                        .fold(ideal_y, f64::max);
                    (ideal_x, max_box_top.max(max_stick) + y_pad)
                }
            }
        };

        placed_boxes.push((
            best_x - 0.5 * box_w,
            best_x + 0.5 * box_w,
            best_y,
            best_y + box_h,
        ));
        placements.push((mz, rel, matched, text, best_x, best_y));
    }

    // Emit annotations in deterministic ascending m/z order.
    placements.sort_by(|a, b| a.0.total_cmp(&b.0));

    let sign = if is_query { 1.0 } else { -1.0 };
    let valign = if is_query {
        TextVAlign::Bottom
    } else {
        TextVAlign::Top
    };

    let mut leader_x = Vec::new();
    let mut leader_y = Vec::new();
    let mut extents = MsSideLabelExtents::default();

    for (mz, rel, matched, text, lx, y_abs) in placements {
        let y_tip = sign * rel;
        let y_lbl = sign * y_abs;
        if (lx - mz).abs() > 1e-6 || (y_abs - (rel + 5.0)).abs() > 1.0 {
            leader_x.extend_from_slice(&[mz, lx, f64::NAN]);
            leader_y.extend_from_slice(&[y_tip + sign * 1.0, y_lbl - sign * 0.8, f64::NAN]);
        }
        ax.annotations.push(make_annotation(
            text,
            (lx, y_lbl),
            if matched {
                matched_color
            } else {
                fallback_color
            },
            font_size,
            TextAlign::Center,
            valign,
            if matched {
                FontWeight::Medium
            } else {
                FontWeight::Normal
            },
            false,
        ));

        let y_top = y_abs + box_h;
        extents.max_y_top = extents.max_y_top.max(y_top);
        if lx + 0.5 * box_w >= right_zone_x {
            extents.right_zone_max_y_top = extents.right_zone_max_y_top.max(y_top);
        }
    }

    if !leader_x.is_empty() {
        ax.series.push(make_line_series(
            leader_x,
            leader_y,
            fallback_color,
            0.6,
            LineStyle::Solid,
            0.55,
            None,
            zorder,
        ));
    }

    extents
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::test_axes;
    use crate::spec::SeriesSpec;

    fn lorentzian(x: f64, center: f64, height: f64, gamma: f64) -> f64 {
        let u = (x - center) / gamma;
        height / (1.0 + u * u)
    }

    #[test]
    fn pick_peaks_finds_prominent_peaks_respects_distance_and_handles_descending_x() {
        // Synthetic 3-peak spectrum with a tiny noise bump and a closely spaced shoulder
        let n = 401;
        let x: Vec<f64> = (0..n).map(|i| 10.0 - (i as f64) * 0.025).collect(); // descending ppm
        let y: Vec<f64> = x
            .iter()
            .map(|&v| {
                lorentzian(v, 7.25, 1.0, 0.08)
                    + lorentzian(v, 3.65, 0.75, 0.08)
                    + lorentzian(v, 3.50, 0.35, 0.05) // close shoulder within 0.15
                    + lorentzian(v, 1.25, 0.90, 0.08)
                    + lorentzian(v, 5.00, 0.03, 0.04) // below prominence
            })
            .collect();

        let peaks = pick_peaks(&x, &y, 0.15, 0.4, 5);
        assert_eq!(peaks.len(), 3, "expected 3 main peaks, got {peaks:?}");
        let peak_xs: Vec<f64> = peaks.iter().map(|&i| x[i]).collect();
        // Returned sorted by ascending x
        assert!((peak_xs[0] - 1.25).abs() < 0.05);
        assert!((peak_xs[1] - 3.65).abs() < 0.05);
        assert!((peak_xs[2] - 7.25).abs() < 0.05);

        // Edge cases: NaN/Inf/empty/mismatched never panic, and NaN gaps are never bridged
        assert!(pick_peaks(&[], &[], 0.1, 0.1, 5).is_empty());
        assert!(pick_peaks(&[0.0, 1.0], &[1.0], 0.1, 0.1, 5).is_empty());
        let nan_x = [0.0, 1.0, f64::NAN, 2.0, 3.0, 4.0];
        let nan_y = [0.0, 1.0, f64::INFINITY, 5.0, 1.0, 0.0];
        // Index 3 sits directly on a NaN gap boundary so it must NOT form a spurious peak.
        assert!(pick_peaks(&nan_x, &nan_y, 0.5, 0.1, 5).is_empty());
        // True interior peaks inside contiguous finite runs on either side of a NaN gap ARE found.
        let nan_x2 = [0.0, 1.0, 2.0, f64::NAN, 3.0, 4.0, 5.0];
        let nan_y2 = [0.0, 3.0, 0.0, f64::INFINITY, 0.0, 5.0, 0.0];
        assert_eq!(pick_peaks(&nan_x2, &nan_y2, 0.5, 0.1, 5), vec![1, 5]);
    }

    #[test]
    fn deconflict_label_positions_preserves_monotonicity_and_min_sep() {
        // Dense cluster of colliding peaks plus an isolated peak
        let xs = [1.20, 1.22, 1.25, 1.26, 1.28, 4.50, 7.25, 7.27];
        let min_sep = 0.25;
        let out = deconflict_label_positions(&xs, min_sep);

        assert_eq!(out.len(), xs.len());
        for w in out.windows(2) {
            assert!(
                w[1] - w[0] >= min_sep - 1e-9,
                "monotonicity or min_sep violated: {} -> {} (diff = {})",
                w[0],
                w[1],
                w[1] - w[0]
            );
        }
        // Isolated peak at 4.50 should remain unshifted
        assert!((out[5] - 4.50).abs() < 1e-6);

        // Descending input preserves descending order with >= min_sep gap
        let desc = [7.30, 7.28, 7.25, 1.20];
        let out_desc = deconflict_label_positions(&desc, 0.20);
        for w in out_desc.windows(2) {
            assert!(w[0] - w[1] >= 0.20 - 1e-9);
        }

        // Degenerate / NaN inputs are safe
        assert!(deconflict_label_positions(&[], 0.2).is_empty());
        let with_nan = deconflict_label_positions(&[1.0, f64::NAN, 1.05], 0.5);
        assert!(with_nan[1].is_nan());
        assert!((with_nan[2] - with_nan[0]) >= 0.5 - 1e-9);
    }

    #[test]
    fn ms_cosine_similarity_is_one_on_identical_and_zero_on_disjoint() {
        let mz = [77.04, 105.03, 122.04, 149.02, 180.06];
        let inten = [35.0, 100.0, 48.0, 22.0, 65.0];

        let (score_same, matches_same) = ms_cosine_similarity(&mz, &inten, &mz, &inten, 0.01);
        assert!(
            (score_same - 1.0).abs() < 1e-12,
            "identical spectra must have cosine = 1.0, got {score_same}"
        );
        assert_eq!(matches_same.len(), mz.len());

        // Scale invariance: multiplying reference intensities by 7.5 still yields 1.0
        let scaled: Vec<f64> = inten.iter().map(|v| v * 7.5).collect();
        let (score_scaled, _) = ms_cosine_similarity(&mz, &inten, &mz, &scaled, 0.01);
        assert!((score_scaled - 1.0).abs() < 1e-12);

        // Disjoint spectra yield 0.0
        let other_mz = [55.0, 91.0, 200.0];
        let other_int = [50.0, 80.0, 40.0];
        let (score_disjoint, matches_disjoint) =
            ms_cosine_similarity(&mz, &inten, &other_mz, &other_int, 0.02);
        assert_eq!(score_disjoint, 0.0);
        assert!(matches_disjoint.is_empty());
    }

    #[test]
    fn apply_nmr_spectrum_inverts_x_emits_integrals_and_multiplet_tree() {
        let mut ax = test_axes();
        let theme = Theme::ultraplot();

        // Synthetic ethanol-like 1H NMR: triplet ~1.25 ppm (3H), quartet ~3.70 ppm (2H), singlet ~2.60 ppm (1H)
        let n = 801;
        let ppm: Vec<f64> = (0..n).map(|i| (i as f64) * 0.01).collect(); // 0..8 ppm
        let intensity: Vec<f64> = ppm
            .iter()
            .map(|&d| {
                // Triplet centered at 1.25 (J = 7 Hz at 400 MHz => 0.0175 ppm)
                lorentzian(d, 1.2325, 0.45, 0.012)
                    + lorentzian(d, 1.25, 0.90, 0.012)
                    + lorentzian(d, 1.2675, 0.45, 0.012)
                    // Singlet at 2.60
                    + lorentzian(d, 2.60, 0.55, 0.015)
                    // Quartet at 3.70
                    + lorentzian(d, 3.67375, 0.25, 0.012)
                    + lorentzian(d, 3.69125, 0.75, 0.012)
                    + lorentzian(d, 3.70875, 0.75, 0.012)
                    + lorentzian(d, 3.72625, 0.25, 0.012)
            })
            .collect();

        let cfg = NmrSpectrumConfig {
            integrals: vec![
                NmrIntegralRegion::new(1.05, 1.45),
                NmrIntegralRegion::new(2.45, 2.75),
                NmrIntegralRegion::new(3.50, 3.90),
            ],
            multiplets: vec![
                NmrMultipletTree::new(3.70, vec![7.0, 7.0, 7.0], 400.0).with_label("q, J = 7.0 Hz"),
            ],
            ..NmrSpectrumConfig::default()
        };

        let res = apply_nmr_spectrum(&mut ax, &ppm, &intensity, &cfg, &theme)
            .expect("apply_nmr_spectrum");

        assert!(ax.config.invert_x, "NMR x-axis must be inverted");
        assert_eq!(
            ax.config.xlabel.as_deref(),
            Some("Chemical shift ($\\delta$, ppm)")
        );
        assert!(!res.peak_indices.is_empty());
        assert_eq!(res.integrals.len(), 3);
        // Normalized smallest integral is 1.0
        let min_norm = res
            .integrals
            .iter()
            .map(|t| t.3)
            .fold(f64::INFINITY, f64::min);
        assert!((min_norm - 1.0).abs() < 1e-6);

        // Spectrum line + peak leader line + integral curve + multiplet tree = 4 Line series
        assert_eq!(ax.series.len(), 4);
        assert!(!ax.annotations.is_empty());
        assert!(!ax.patches.is_empty()); // baseline HLine

        // Length mismatch returns Err
        assert!(apply_nmr_spectrum(&mut ax, &[1.0, 2.0], &[1.0], &cfg, &theme).is_err());
    }

    #[test]
    fn apply_ir_spectrum_supports_transmittance_and_absorbance_modes() {
        let theme = Theme::ultraplot();
        let n = 361;
        let wn: Vec<f64> = (0..n).map(|i| 400.0 + (i as f64) * 10.0).collect(); // 400..4000 cm^-1
        // Transmittance spectrum (%T): strong O-H at 3350, C=O at 1720, fingerprint at 1050
        let trans: Vec<f64> = wn
            .iter()
            .map(|&v| {
                96.0 - lorentzian(v, 3350.0, 55.0, 90.0)
                    - lorentzian(v, 1720.0, 72.0, 28.0)
                    - lorentzian(v, 1050.0, 48.0, 35.0)
            })
            .collect();

        let mut ax_t = test_axes();
        let res_t = apply_ir_spectrum(&mut ax_t, &wn, &trans, &IrSpectrumConfig::default(), &theme)
            .expect("apply_ir_spectrum transmittance");

        assert!(ax_t.config.invert_x, "IR x-axis must be inverted");
        assert_eq!(
            ax_t.config.xlabel.as_deref(),
            Some("Wavenumber ($\\tilde{\\nu}$, cm$^{-1}$)")
        );
        assert_eq!(
            ax_t.config.ylabel.as_deref(),
            Some("Transmittance ($T$, %)")
        );
        assert_eq!(res_t.peak_indices.len(), 3);
        let picked_wn: Vec<f64> = res_t.peak_indices.iter().map(|&i| wn[i]).collect();
        assert!((picked_wn[0] - 1050.0).abs() <= 20.0);
        assert!((picked_wn[1] - 1720.0).abs() <= 20.0);
        assert!((picked_wn[2] - 3350.0).abs() <= 20.0);
        // Functional-group VSpan patches emitted (O-H, C-H, C=O, Fingerprint)
        let vspans = ax_t
            .patches
            .iter()
            .filter(|p| matches!(p, PatchSpec::VSpan { .. }))
            .count();
        assert_eq!(vspans, 4);

        // Absorbance mode
        let abs_y: Vec<f64> = trans
            .iter()
            .map(|&t| (100.0 / t.max(1.0)).log10())
            .collect();
        let mut ax_a = test_axes();
        let cfg_a = IrSpectrumConfig {
            mode: IrMode::Absorbance,
            ..IrSpectrumConfig::default()
        };
        let res_a = apply_ir_spectrum(&mut ax_a, &wn, &abs_y, &cfg_a, &theme)
            .expect("apply_ir_spectrum absorbance");
        assert_eq!(ax_a.config.ylabel.as_deref(), Some("Absorbance ($A$)"));
        assert_eq!(res_a.peak_indices.len(), 3);
    }

    #[test]
    fn apply_ms_mirror_emits_butterfly_sticks_cosine_badge_and_neutral_loss_arrow() {
        let mut ax = test_axes();
        let theme = Theme::ultraplot();

        let q_mz = [77.04, 105.03, 122.04, 140.05, 180.06];
        let q_int = [35.0, 100.0, 48.0, 15.0, 65.0];
        let r_mz = [77.04, 105.035, 122.04, 162.05, 180.06];
        let r_int = [38.0, 95.0, 50.0, 20.0, 62.0];

        let cfg = MsMirrorConfig {
            mz_tolerance: 0.02,
            neutral_losses: vec![
                MsNeutralLoss::new(180.06, 122.04).with_label("-C2H2O2 (58.02 Da)"),
            ],
            ..MsMirrorConfig::default()
        };

        let res = apply_ms_mirror(&mut ax, &q_mz, &q_int, &r_mz, &r_int, &cfg, &theme)
            .expect("apply_ms_mirror");

        assert_eq!(res.n_query_peaks, 5);
        assert_eq!(res.n_ref_peaks, 5);
        assert_eq!(res.matched_peaks.len(), 4);
        assert!(res.cosine_similarity > 0.95 && res.cosine_similarity < 1.0);

        // Verify query sticks go UP (+y) and reference sticks go DOWN (-y)
        let mut has_pos = false;
        let mut has_neg = false;
        for s in &ax.series {
            if let SeriesSpec::Line { y, .. } = s {
                if y.iter().any(|&v| v.is_finite() && v > 50.0) {
                    has_pos = true;
                }
                if y.iter().any(|&v| v.is_finite() && v < -50.0) {
                    has_neg = true;
                }
            }
        }
        assert!(
            has_pos && has_neg,
            "mirror plot must have both + and - sticks"
        );

        // Cosine badge present in axes fraction coordinates
        assert!(
            ax.annotations
                .iter()
                .any(|a| a.in_axes_fraction && a.text.contains("Cosine =")),
            "cosine similarity badge must be emitted"
        );
        // Zero baseline HLine and neutral-loss Arrow patch emitted
        assert!(
            ax.patches
                .iter()
                .any(|p| matches!(p, PatchSpec::HLine { y, .. } if *y == 0.0))
        );
        assert!(
            ax.patches
                .iter()
                .any(|p| matches!(p, PatchSpec::Arrow { .. }))
        );
    }

    #[test]
    fn graceful_handling_of_empty_nan_inf_and_flat_plateau_inputs() {
        let theme = Theme::ultraplot();

        // Flat-top plateau peak is resolved at its midpoint
        let x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let y = [0.0, 1.0, 5.0, 5.0, 5.0, 0.0];
        let plateau_peaks = pick_peaks(&x, &y, 1.0, 0.1, 3);
        assert_eq!(plateau_peaks, vec![3]);

        // Empty and all-NaN spectra never panic and return clean Ok results
        let mut ax_nmr = test_axes();
        let res_nmr = apply_nmr_spectrum(
            &mut ax_nmr,
            &[f64::NAN, f64::INFINITY],
            &[1.0, f64::NEG_INFINITY],
            &NmrSpectrumConfig::default(),
            &theme,
        )
        .expect("nan nmr");
        assert!(ax_nmr.config.invert_x);
        assert!(res_nmr.peak_indices.is_empty());

        let mut ax_ir = test_axes();
        let res_ir = apply_ir_spectrum(&mut ax_ir, &[], &[], &IrSpectrumConfig::default(), &theme)
            .expect("empty ir");
        assert!(ax_ir.config.invert_x);
        assert!(res_ir.peak_indices.is_empty());

        let mut ax_ms = test_axes();
        let res_ms = apply_ms_mirror(
            &mut ax_ms,
            &[f64::NAN, 100.0],
            &[10.0, -5.0],
            &[],
            &[],
            &MsMirrorConfig::default(),
            &theme,
        )
        .expect("degenerate ms");
        assert_eq!(res_ms.cosine_similarity, 0.0);
        assert_eq!(res_ms.n_query_peaks, 0);
        assert_eq!(res_ms.n_ref_peaks, 0);

        assert_eq!(IrMode::from_name("%T").unwrap(), IrMode::Transmittance);
        assert_eq!(IrMode::from_name("absorbance").unwrap(), IrMode::Absorbance);
        assert!(IrMode::from_name("unknown").is_err());
    }

    #[test]
    fn ms_cosine_similarity_handles_extreme_intensity_scaling_without_overflow_or_underflow() {
        let mz = [77.04, 105.03, 122.04, 180.06];
        let huge = [3.5e200, 1.0e201, 4.8e200, 6.5e200];
        let tiny = [3.5e-200, 1.0e-199, 4.8e-200, 6.5e-200];
        let ultra_huge = [1.0e305, 5.0e304, 2.0e305, 8.0e304];
        let ultra_tiny = [1.0e-305, 5.0e-306, 2.0e-305, 8.0e-306];

        let (score_huge, m_huge) = ms_cosine_similarity(&mz, &huge, &mz, &huge, 0.01);
        assert!(
            (score_huge - 1.0).abs() < 1e-12,
            "huge identical spectra must yield cosine = 1.0, got {score_huge}"
        );
        assert_eq!(m_huge.len(), mz.len());

        let (score_tiny, m_tiny) = ms_cosine_similarity(&mz, &tiny, &mz, &tiny, 0.01);
        assert!(
            (score_tiny - 1.0).abs() < 1e-12,
            "tiny identical spectra must yield cosine = 1.0, got {score_tiny}"
        );
        assert_eq!(m_tiny.len(), mz.len());

        let (score_cross, m_cross) = ms_cosine_similarity(&mz, &huge, &mz, &tiny, 0.01);
        assert!(
            (score_cross - 1.0).abs() < 1e-12,
            "cross-scale identical spectra must yield cosine = 1.0, got {score_cross}"
        );
        assert_eq!(m_cross.len(), mz.len());

        let (score_ultra, m_ultra) = ms_cosine_similarity(&mz, &ultra_huge, &mz, &ultra_tiny, 0.01);
        assert!((score_ultra - 1.0).abs() < 1e-12);
        assert_eq!(m_ultra.len(), mz.len());
    }

    #[test]
    fn match_ms_peaks_and_cosine_solve_exact_bipartite_matching() {
        // Classic greedy-failure counterexample: greedy picks (100.025, 100.01) and drops the rest.
        let q_mz = [100.00, 100.025];
        let q_int = [90.0, 100.0];
        let r_mz = [100.01, 100.03];
        let r_int = [100.0, 80.0];

        let (score, matches) = ms_cosine_similarity(&q_mz, &q_int, &r_mz, &r_int, 0.02);
        assert_eq!(
            matches.len(),
            2,
            "optimal 1-to-1 matching must pair both peaks"
        );
        assert_eq!(matches[0].query_idx, 0);
        assert_eq!(matches[0].ref_idx, 0);
        assert_eq!(matches[1].query_idx, 1);
        assert_eq!(matches[1].ref_idx, 1);

        let expected = (90.0 * 100.0 + 100.0 * 80.0)
            / ((90.0_f64.powi(2) + 100.0_f64.powi(2)).sqrt()
                * (100.0_f64.powi(2) + 80.0_f64.powi(2)).sqrt());
        assert!(
            (score - expected).abs() < 1e-12 && score > 0.98,
            "expected optimal cosine {expected}, got {score}"
        );

        // Asymmetric component (3 query x 2 ref -> transposed Hungarian path).
        let q3_mz = [200.00, 200.02, 200.04];
        let q3_int = [85.0, 100.0, 90.0];
        let r2_mz = [200.01, 200.03];
        let r2_int = [100.0, 95.0];
        let m32 = match_ms_peaks(&q3_mz, &q3_int, &r2_mz, &r2_int, 0.015);
        // Best 2 pairs: (q1=100, r0=100) + (q2=90, r1=95) => 10000 + 8550 = 18550
        // vs (q0=85, r0=100) + (q1=100, r1=95) => 8500 + 9500 = 18000.
        assert_eq!(m32.len(), 2);
        let weight_sum: f64 = m32
            .iter()
            .map(|m| q3_int[m.query_idx] * r2_int[m.ref_idx])
            .sum();
        assert!(
            (weight_sum - 18_550.0).abs() < 1e-9,
            "got weight sum {weight_sum}"
        );
    }

    #[test]
    fn nmr_multiplet_tree_clears_peak_labels_without_overlap() {
        let mut ax = test_axes();
        let theme = Theme::ultraplot();

        let n = 801;
        let ppm: Vec<f64> = (0..n).map(|i| (i as f64) * 0.01).collect();
        let intensity: Vec<f64> = ppm
            .iter()
            .map(|&d| {
                lorentzian(d, 3.67375, 0.25, 0.012)
                    + lorentzian(d, 3.69125, 0.75, 0.012)
                    + lorentzian(d, 3.70875, 0.75, 0.012)
                    + lorentzian(d, 3.72625, 0.25, 0.012)
            })
            .collect();

        let cfg = NmrSpectrumConfig {
            auto_pick_peaks: true,
            multiplets: vec![
                NmrMultipletTree::new(3.70, vec![7.0, 7.0, 7.0], 400.0).with_label("q, J = 7.0 Hz"),
            ],
            ..NmrSpectrumConfig::default()
        };

        let res = apply_nmr_spectrum(&mut ax, &ppm, &intensity, &cfg, &theme)
            .expect("apply_nmr_spectrum");
        assert!(!res.peak_indices.is_empty());

        // Find highest peak label annotation near 3.70 ppm (numeric peak labels).
        let peak_label_max_y = ax
            .annotations
            .iter()
            .filter(|a| a.text != "q, J = 7.0 Hz")
            .map(|a| a.y)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(peak_label_max_y.is_finite());

        // Last series is the multiplet tree; find its lowest finite y (bottom of leaf drops).
        let tree_min_y = match ax.series.last() {
            Some(SeriesSpec::Line { y, .. }) => y
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(f64::INFINITY, f64::min),
            other => panic!("expected multiplet tree Line series, got {other:?}"),
        };

        let y_span = intensity.iter().copied().fold(0.0_f64, f64::max);
        let expected_label_top = peak_label_max_y + 0.075 * y_span;
        assert!(
            tree_min_y > expected_label_top,
            "multiplet leaf bottom ({tree_min_y}) must clear peak label top ({expected_label_top})"
        );

        let (_, ylim_top) = ax.config.ylim.expect("auto ylim");
        let mp_lbl = ax
            .annotations
            .iter()
            .find(|a| a.text == "q, J = 7.0 Hz")
            .expect("multiplet label");
        assert!(ylim_top > mp_lbl.y + 0.05 * y_span);
    }

    #[test]
    fn ms_mirror_neutral_loss_arrows_and_cosine_badge_clear_peak_labels() {
        let mut ax = test_axes();
        let theme = Theme::ultraplot();

        // Place base peak (100%) on the right half so both neutral-loss and cosine badge clearance are exercised.
        let q_mz = [77.04, 122.04, 180.06];
        let q_int = [35.0, 55.0, 100.0];
        let r_mz = [77.04, 122.04, 180.06];
        let r_int = [40.0, 50.0, 100.0];

        let cfg = MsMirrorConfig {
            neutral_losses: vec![MsNeutralLoss::new(180.06, 122.04).with_label("-58.02 Da")],
            ..MsMirrorConfig::default()
        };

        apply_ms_mirror(&mut ax, &q_mz, &q_int, &r_mz, &r_int, &cfg, &theme)
            .expect("apply_ms_mirror");

        let base_peak_lbl = ax
            .annotations
            .iter()
            .find(|a| !a.in_axes_fraction && a.text == "180.06" && a.y > 0.0)
            .expect("query base peak label");
        let label_h = 10.5;
        let base_peak_top = base_peak_lbl.y + label_h;

        let nl_arrow_y = ax
            .patches
            .iter()
            .find_map(|p| match p {
                PatchSpec::Arrow { y, .. } => Some(*y),
                _ => None,
            })
            .expect("neutral loss arrow");
        assert!(
            nl_arrow_y > base_peak_top + 4.0,
            "neutral-loss arrow ({nl_arrow_y}) must sit cleanly above base-peak label top ({base_peak_top})"
        );

        let (ylim_lo, ylim_hi) = ax.config.ylim.expect("auto ylim");
        let nl_lbl = ax
            .annotations
            .iter()
            .find(|a| a.text == "-58.02 Da")
            .expect("neutral-loss label");
        let nl_top_frac = ((nl_lbl.y + label_h) - ylim_lo) / (ylim_hi - ylim_lo);
        let base_top_frac = (base_peak_top - ylim_lo) / (ylim_hi - ylim_lo);
        assert!(
            base_top_frac < 0.85 && nl_top_frac <= 0.85,
            "right-side peak ({base_top_frac:.3}) and neutral-loss ({nl_top_frac:.3}) must clear cosine badge"
        );
    }

    #[test]
    fn pick_peaks_handles_prominence_overflow_descending_dupx_and_large_n() {
        // Huge opposite-sign finite extremes overflow `peak - saddle` to +inf; must not be dropped.
        let x_ext = [0.0, 1.0, 2.0];
        let y_ext = [-1.0e308, 1.0e308, -1.0e308];
        assert_eq!(pick_peaks(&x_ext, &y_ext, 1.0, 0.1, 3), vec![1]);

        // Descending trace with duplicate x that is monotonically decreasing must produce ZERO fake peaks.
        let x_desc_mono = [4.0, 3.0, 3.0, 2.0];
        let y_desc_mono = [5.0, 4.0, 1.0, 0.0];
        assert!(pick_peaks(&x_desc_mono, &y_desc_mono, 0.1, 0.0, 5).is_empty());

        // Descending trace with a genuine peak at a duplicate x preserves exact prominence.
        let x_desc_peak = [4.0, 3.0, 3.0, 2.0];
        let y_desc_peak = [4.0, 5.0, 1.0, 0.0];
        assert_eq!(pick_peaks(&x_desc_peak, &y_desc_peak, 0.5, 0.0, 5), vec![1]);
        // True prominence is 5.0 - 4.0 = 1.0, NOT 4.0 (which the old reversed sort produced).
        assert!(pick_peaks(&x_desc_peak, &y_desc_peak, 2.0, 0.0, 5).is_empty());

        // Verify O(N) monotonic-stack prominence bounds match brute-force O(N^2) on noisy spectrum.
        let m = 256;
        let run: Vec<usize> = (0..m).collect();
        let noisy_y: Vec<f64> = (0..m)
            .map(|i| {
                let t = i as f64;
                ((t * 0.37).sin() * 2.0 + (t * 1.13).cos()).round() * 0.5
            })
            .collect();
        let (lmin, rmin) = compute_run_prominence_bounds(&run, &noisy_y);
        for mid in 0..m {
            let py = noisy_y[mid];
            let mut brute_l = py;
            let mut i = mid;
            while i > 0 {
                i -= 1;
                brute_l = brute_l.min(noisy_y[i]);
                if noisy_y[i] > py {
                    break;
                }
            }
            let mut brute_r = py;
            let mut j = mid + 1;
            while j < m {
                brute_r = brute_r.min(noisy_y[j]);
                if noisy_y[j] > py {
                    break;
                }
                j += 1;
            }
            assert!((lmin[mid] - brute_l).abs() < 1e-12);
            assert!((rmin[mid] - brute_r).abs() < 1e-12);
        }

        // Large-N O(N) scalability test: 50,000 samples with 5 embedded peaks.
        let big_n = 50_000usize;
        let big_x: Vec<f64> = (0..big_n).map(|i| i as f64).collect();
        let mut big_y: Vec<f64> = (0..big_n).map(|i| ((i % 7) as f64) * 0.01).collect();
        for &pos in &[5_000usize, 15_000, 25_000, 35_000, 45_000] {
            big_y[pos] = 10.0;
        }
        let found = pick_peaks(&big_x, &big_y, 5.0, 500.0, 10);
        assert_eq!(found, vec![5_000, 15_000, 25_000, 35_000, 45_000]);
    }

    #[test]
    fn pick_peaks_prominence_nms_prefers_sharp_peak_over_broad_hump_ripple() {
        // Broad hump summit at x=0.5 (h=1.15, prom=1.15) with a tiny flank ripple at x=4.0
        // (h=1.02, prom=0.02) next to a sharp prominent peak at x=6.0 (h=0.95, prom=0.95).
        let x = [0.0, 0.5, 3.0, 4.0, 4.5, 5.0, 6.0, 7.0];
        let y = [0.0, 1.15, 1.00, 1.02, 1.00, 0.0, 0.95, 0.0];

        // Within min_distance_x = 3.0, ripple (x=4.0) and sharp peak (x=6.0) compete.
        let by_prom = pick_peaks(&x, &y, 0.01, 3.0, 2);
        assert_eq!(
            by_prom,
            vec![1, 6],
            "prominence-descending NMS must keep sharp peak over tiny flank ripple"
        );

        let by_height = pick_peaks_with_priority(&x, &y, 0.01, 3.0, 2, PeakPriority::Height);
        assert_eq!(by_height, vec![1, 3]);
    }

    #[test]
    fn bounded_deconfliction_2d_ms_labels_and_ir_band_labels_prevent_collisions() {
        // 1. Bounded PAV keeps edge cluster strictly within [0.0, 10.0] while honoring min_sep.
        let edge_xs = [0.05, 0.10, 0.15, 0.20];
        let bounded = deconflict_label_positions_bounded(&edge_xs, 0.5, 0.0, 10.0);
        for &v in &bounded {
            assert!((0.0..=10.0).contains(&v), "out of bounds: {v}");
        }
        for w in bounded.windows(2) {
            assert!(w[1] - w[0] >= 0.5 - 1e-9, "min_sep violated: {bounded:?}");
        }

        // 2. Font-aware spacing scales up with font size.
        let small_sep = estimate_label_min_sep(10.0, 7.0, 5);
        let large_sep = estimate_label_min_sep(10.0, 14.0, 5);
        assert!(large_sep > small_sep * 1.5);

        // 3. 2D MS label deconfliction keeps base peak unshifted and avoids tall stick collision.
        let mut ax_ms = test_axes();
        let theme = Theme::ultraplot();
        let q_mz = [100.0, 102.0, 200.0];
        let q_int = [100.0, 20.0, 50.0];
        apply_ms_mirror(
            &mut ax_ms,
            &q_mz,
            &q_int,
            &q_mz,
            &q_int,
            &MsMirrorConfig::default(),
            &theme,
        )
        .expect("apply_ms_mirror");
        let lbl_100 = ax_ms
            .annotations
            .iter()
            .find(|a| !a.in_axes_fraction && a.text == "100.00" && a.y > 0.0)
            .expect("base peak 100.00");
        let lbl_102 = ax_ms
            .annotations
            .iter()
            .find(|a| !a.in_axes_fraction && a.text == "102.00" && a.y > 0.0)
            .expect("nearby low peak 102.00");
        assert!(
            (lbl_100.x - 100.0).abs() < 1e-9,
            "base peak must stay anchored over its stick, got {}",
            lbl_100.x
        );
        // Low peak label at y ~ 25 must clear the tall stick at x = 100.0 (not overlap it).
        let box_w = estimate_label_min_sep(100.0, 7.5, 6);
        let clears_stick = lbl_102.y >= 101.0 || (lbl_102.x - 0.5 * box_w) >= 100.0;
        assert!(
            clears_stick,
            "low peak label at ({}, {}) collides with tall stick at x=100",
            lbl_102.x, lbl_102.y
        );

        // 4. IR adjacent narrow functional-group band labels are deconflicted inside [xmin, xmax].
        let mut ax_ir = test_axes();
        let wn: Vec<f64> = (0..361).map(|i| 400.0 + (i as f64) * 10.0).collect();
        let trans: Vec<f64> = wn.iter().map(|_| 95.0).collect();
        let cfg_ir = IrSpectrumConfig {
            auto_pick_peaks: false,
            functional_groups: Some(vec![
                IrBandRegion::new(1650.0, 1700.0, "Amide I", None),
                IrBandRegion::new(1700.0, 1750.0, "Ester", None),
                IrBandRegion::new(1750.0, 1800.0, "Anhydride", None),
            ]),
            ..IrSpectrumConfig::default()
        };
        apply_ir_spectrum(&mut ax_ir, &wn, &trans, &cfg_ir, &theme).expect("apply_ir_spectrum");
        let mut band_xs: Vec<f64> = ax_ir.annotations.iter().map(|a| a.x).collect();
        band_xs.sort_by(|a, b| a.total_cmp(b));
        assert_eq!(band_xs.len(), 3);
        for &bx in &band_xs {
            assert!((400.0..=4000.0).contains(&bx));
        }
        for w in band_xs.windows(2) {
            assert!(
                w[1] - w[0] > 150.0,
                "adjacent IR band labels must be separated, got {band_xs:?}"
            );
        }
    }

    #[test]
    fn ms_duplicate_mz_aggregation_centroiding_and_two_pointer_scaling() {
        // Exact-duplicate m/z entries aggregate intensities and keep valid in-bounds original indices.
        let q_mz = [100.0, 100.0, 200.0];
        let q_int = [40.0, 60.0, 50.0];
        let r_mz = [100.0, 200.0];
        let r_int = [100.0, 50.0];

        let (score, matches) = ms_cosine_similarity(&q_mz, &q_int, &r_mz, &r_int, 0.01);
        assert!(
            (score - 1.0).abs() < 1e-12,
            "aggregated duplicate m/z must yield cosine = 1.0, got {score}"
        );
        assert_eq!(matches.len(), 2);
        assert_eq!(matches[0].query_idx, 1); // strongest duplicate at index 1 (60.0 > 40.0)
        assert_eq!(matches[0].ref_idx, 0);
        assert_eq!(matches[1].query_idx, 2);
        assert_eq!(matches[1].ref_idx, 1);

        // Near-duplicate centroiding helper merges within tolerance with weighted mean m/z.
        let (cmz, cint) = centroid_ms_peaks(
            &[100.00, 100.01, 200.00],
            &[1.0e200, 3.0e200, 2.0e200],
            0.02,
        );
        assert_eq!(cmz.len(), 2);
        assert!((cmz[0] - 100.0075).abs() < 1e-12);
        assert!((cint[0] - 4.0e200).abs() / 4.0e200 < 1e-12);
        assert!((cmz[1] - 200.0).abs() < 1e-12);

        // Two-pointer tolerance scan scales cleanly to large spectra (5,000 x 5,000).
        let n = 5_000usize;
        let big_q_mz: Vec<f64> = (0..n).map(|i| 50.0 + (i as f64) * 0.25).collect();
        let big_q_int: Vec<f64> = (0..n).map(|i| 10.0 + ((i % 97) as f64)).collect();
        let big_r_mz: Vec<f64> = (0..n).map(|i| 50.005 + (i as f64) * 0.25).collect();
        let (big_score, big_matches) =
            ms_cosine_similarity(&big_q_mz, &big_q_int, &big_r_mz, &big_q_int, 0.02);
        assert_eq!(big_matches.len(), n);
        assert!((big_score - 1.0).abs() < 1e-12);
    }
}
