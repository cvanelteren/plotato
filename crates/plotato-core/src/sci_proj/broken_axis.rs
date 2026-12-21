//! Pure-Rust multi-segment broken and split-scale axis engine.
//!
//! Configures adjacent Plotato [`AxesSpec`] panels to behave as a single visually
//! continuous axis with one or more scale breaks or split-scale regions (for
//! example, IR spectroscopy split at 2000 cm^-1 with `(4000, 2000)` and
//! `(2000, 400)`, or multi-regime time series with omitted dead intervals).
//!
//! All visual elements emit standard [`AxesSpec`] configuration fields and
//! `in_axes_fraction` [`AnnotationSpec`] markers so SVG, PDF, WGPU, CPU PNG,
//! Typst, and interactive HTML render identically.

use super::make_annotation;
use crate::spec::{AnnotationSpec, AxesSpec, Side};
use crate::ticks::FormatterSpec;
use plotato_style::{SpineVisibility, TextAlign, TextVAlign, Theme};
use serde::{Deserialize, Serialize};

/// One contiguous numeric interval of a broken or split-scale axis.
///
/// Supports both ascending (`lo < hi`) and descending (`lo > hi`, such as
/// wavenumber-descending IR spectra `(4000.0, 2000.0)` and `(2000.0, 400.0)`)
/// intervals. When `weight` is `None`, the panel width or height ratio is
/// proportional to `|hi - lo|`; when `Some(w)` (with finite `w > 0.0`), the
/// explicit weight controls the panel's relative visual share.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AxisSegment {
    pub lo: f64,
    pub hi: f64,
    #[serde(default)]
    pub weight: Option<f64>,
}

impl AxisSegment {
    /// Construct a proportional-width axis segment spanning `lo..=hi`.
    pub fn new(lo: f64, hi: f64) -> Self {
        Self {
            lo,
            hi,
            weight: None,
        }
    }

    /// Attach an explicit relative visual weight to this segment.
    pub fn with_weight(mut self, weight: f64) -> Self {
        self.weight = Some(weight);
        self
    }

    /// Returns `true` when this segment runs in descending order (`lo > hi`).
    pub fn is_descending(&self) -> bool {
        self.lo.is_finite() && self.hi.is_finite() && self.lo > self.hi
    }

    /// Returns finite ascending bounds `(min(lo, hi), max(lo, hi))`, or `None`
    /// if either endpoint is non-finite.
    pub fn ordered_bounds(&self) -> Option<(f64, f64)> {
        if self.lo.is_finite() && self.hi.is_finite() {
            Some((self.lo.min(self.hi), self.lo.max(self.hi)))
        } else {
            None
        }
    }

    /// Returns the non-negative finite span `|hi - lo|`, or `0.0` if non-finite.
    pub fn span(&self) -> f64 {
        self.ordered_bounds().map_or(0.0, |(a, b)| b - a)
    }

    /// Returns `true` if `value` is finite and lies within `[min(lo, hi), max(lo, hi)]`.
    pub fn contains(&self, value: f64) -> bool {
        value.is_finite()
            && self
                .ordered_bounds()
                .is_some_and(|(a, b)| value >= a && value <= b)
    }
}

/// Compute normalized positive width/height ratios for a sequence of axis segments.
///
/// - When all segments leave `weight` as `None`, ratios are proportional to each
///   segment's numeric span `|hi - lo|`.
/// - When segments specify positive finite `weight: Some(w)`, those explicit
///   weights determine the relative proportions.
/// - When weights are mixed (`Some` and `None`), unweighted segments are scaled
///   by their span relative to the mean valid unweighted span so explicit weights
///   and spans combine on a consistent dimensionless scale.
/// - Degenerate (`lo == hi`), non-finite, or non-positive entries fall back
///   gracefully to equal unit weight so the returned ratios are always finite,
///   strictly positive, and safe for [`crate::spec::GridSpec`].
pub fn compute_segment_ratios(segments: &[AxisSegment]) -> Vec<f64> {
    if segments.is_empty() {
        return Vec::new();
    }
    if segments.len() == 1 {
        return vec![1.0];
    }

    let mut unweighted_span_sum = 0.0_f64;
    let mut unweighted_span_count = 0_usize;
    for seg in segments {
        let has_valid_weight = seg.weight.is_some_and(|w| w.is_finite() && w > 0.0);
        if !has_valid_weight {
            let s = seg.span();
            if s.is_finite() && s > 0.0 {
                unweighted_span_sum += s;
                unweighted_span_count += 1;
            }
        }
    }

    let mean_unweighted_span = if unweighted_span_count > 0 {
        unweighted_span_sum / unweighted_span_count as f64
    } else {
        1.0
    };

    let raw: Vec<f64> = segments
        .iter()
        .map(|seg| {
            if let Some(w) = seg.weight
                && w.is_finite()
                && w > 0.0
            {
                return w;
            }
            let s = seg.span();
            if s.is_finite()
                && s > 0.0
                && mean_unweighted_span.is_finite()
                && mean_unweighted_span > 0.0
            {
                s / mean_unweighted_span
            } else {
                1.0
            }
        })
        .collect();

    let total: f64 = raw.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        let eq = 1.0 / segments.len() as f64;
        return vec![eq; segments.len()];
    }

    raw.into_iter().map(|v| v / total).collect()
}

/// Convert `diagonal_slash_size` (either axes-fraction in `(0, 1]` like `0.015`
/// or explicit point size `> 1.0`) into a crisp annotation font size in points.
/// Returns `None` if `diagonal_slash_size` is non-finite or `<= 0.0`.
fn resolve_slash_font_size(diagonal_slash_size: f64) -> Option<f64> {
    if !diagonal_slash_size.is_finite() || diagonal_slash_size <= 0.0 {
        return None;
    }
    if diagonal_slash_size <= 1.0 {
        Some((diagonal_slash_size * 450.0).clamp(5.0, 24.0))
    } else {
        Some(diagonal_slash_size.clamp(4.0, 36.0))
    }
}

/// Construct a single diagonal break slash marker positioned in axes-fraction
/// coordinates (`[0, 1] x [0, 1]`) so it renders unclipped across all backends.
fn make_break_slash_marker(
    x_frac: f64,
    y_frac: f64,
    font_size_pt: f64,
    rotation_deg: f64,
    theme: &Theme,
) -> AnnotationSpec {
    let mut ann = make_annotation(
        "/".to_string(),
        [x_frac, y_frac],
        theme.axes_edgecolor,
        font_size_pt,
        TextAlign::Center,
        TextVAlign::Center,
    );
    ann.in_axes_fraction = true;
    ann.rotation_deg = rotation_deg;
    ann
}

/// Apply segment bounds `(lo, hi)` and inversion flag cleanly to an axis limit pair.
fn resolve_axis_limits(seg: &AxisSegment) -> Option<((f64, f64), bool)> {
    let (a, b) = seg.ordered_bounds()?;
    let lim = if (b - a) > 0.0 {
        (a, b)
    } else {
        (a - 0.5, b + 0.5)
    };
    Some((lim, seg.is_descending()))
}

fn configure_broken_axes_impl(
    axes: &mut [AxesSpec],
    segments: &[AxisSegment],
    diagonal_slash_size: f64,
    theme: &Theme,
    is_x: bool,
) {
    let n = axes.len().min(segments.len());
    if n == 0 {
        return;
    }

    let slash_fs = resolve_slash_font_size(diagonal_slash_size);

    for i in 0..n {
        let ax = &mut axes[i];
        let seg = &segments[i];

        if let Some((lim, inverted)) = resolve_axis_limits(seg) {
            if is_x {
                ax.config.xlim = Some(lim);
                ax.config.invert_x = inverted;
            } else {
                ax.config.ylim = Some(lim);
                ax.config.invert_y = inverted;
            }
        }

        let has_prev_gap = i > 0;
        let has_next_gap = i + 1 < n;

        let base = ax.config.spines.unwrap_or(theme.axes_spines);
        let spines = if is_x {
            SpineVisibility {
                left: !has_prev_gap && base.left,
                right: !has_next_gap && base.right,
                top: base.top,
                bottom: base.bottom,
            }
        } else {
            SpineVisibility {
                left: base.left,
                right: base.right,
                top: !has_prev_gap && base.top,
                bottom: !has_next_gap && base.bottom,
            }
        };
        ax.config.spines = Some(spines);

        if is_x {
            let hide_y = match ax.config.y_tick_loc {
                Some(Side::Right) => has_next_gap || (has_prev_gap && !spines.right),
                _ => has_prev_gap,
            };
            if hide_y {
                ax.config.y_formatter = Some(FormatterSpec::Null);
                ax.config.yticklabels = Some(Vec::new());
                ax.config.ytick_len_pt = Some(0.0);
            }
        } else {
            let hide_x = match ax.config.x_tick_loc {
                Some(Side::Top) => has_prev_gap || (has_next_gap && !spines.top),
                _ => has_next_gap,
            };
            if hide_x {
                ax.config.x_formatter = Some(FormatterSpec::Null);
                ax.config.xticklabels = Some(Vec::new());
                ax.config.xtick_len_pt = Some(0.0);
            }
        }

        if let Some(fs) = slash_fs {
            // Rotate `/` 30 deg clockwise for vertical spines so it cuts diagonally across breaks.
            let rot = if is_x { 0.0 } else { 30.0 };
            let (perp_a, perp_b) = if is_x {
                (spines.bottom, spines.top)
            } else {
                (spines.left, spines.right)
            };
            let push_pair = |ax: &mut AxesSpec, along: f64| {
                for (visible, across) in [(perp_a, 0.0), (perp_b, 1.0)] {
                    if visible {
                        let (xf, yf) = if is_x {
                            (along, across)
                        } else {
                            (across, along)
                        };
                        ax.annotations
                            .push(make_break_slash_marker(xf, yf, fs, rot, theme));
                    }
                }
            };
            if has_next_gap {
                push_pair(ax, if is_x { 1.0 } else { 0.0 });
            }
            if has_prev_gap {
                push_pair(ax, if is_x { 0.0 } else { 1.0 });
            }
        }
    }
}

/// Configure a horizontal row of [`AxesSpec`] panels (ordered left-to-right) as a
/// broken or split-scale X-axis.
///
/// For each paired `(ax, seg)`:
/// - Sets `xlim` from `(seg.lo, seg.hi)` and sets `invert_x = seg.is_descending()`
///   (supporting descending spectroscopy scales like `(4000.0, 2000.0)` and `(2000.0, 400.0)`).
/// - Hides interior vertical spines between adjacent segments (`right` on all but
///   the last segment, `left` on all but the first segment) while preserving outer
///   spines and horizontal top/bottom spines from `ax.config.spines` or `theme`.
/// - Hides interior Y-tick labels (and interior Y-tick marks) on segments after the
///   first, unless the rightmost segment explicitly puts Y-ticks on a visible right spine.
/// - Emits diagonal break slash markers (`//` across each gap) on visible top and
///   bottom spines via `in_axes_fraction` [`AnnotationSpec`] markers when
///   `diagonal_slash_size` is finite and positive.
pub fn configure_broken_x_axes(
    axes: &mut [AxesSpec],
    segments: &[AxisSegment],
    diagonal_slash_size: f64,
    theme: &Theme,
) {
    configure_broken_axes_impl(axes, segments, diagonal_slash_size, theme, true);
}

/// Configure a vertical column of [`AxesSpec`] panels (ordered top-to-bottom,
/// matching `FigureSpec::subplots(nrows, 1)` and `GridSpec::height_ratios`) as a
/// broken or split-scale Y-axis.
///
/// For each paired `(ax, seg)`:
/// - Sets `ylim` from `(seg.lo, seg.hi)` and sets `invert_y = seg.is_descending()`.
/// - Hides interior horizontal spines between adjacent segments (`bottom` on all
///   but the last/bottom segment, `top` on all but the first/top segment) while
///   preserving outer horizontal spines and vertical left/right spines.
/// - Hides interior X-tick labels (and interior X-tick marks) on segments above
///   the bottom segment, unless the topmost segment explicitly puts X-ticks on a
///   visible top spine.
/// - Emits diagonal break slash markers (`//` across each vertical gap) on visible
///   left and right spines via `in_axes_fraction` [`AnnotationSpec`] markers when
///   `diagonal_slash_size` is finite and positive.
pub fn configure_broken_y_axes(
    axes: &mut [AxesSpec],
    segments: &[AxisSegment],
    diagonal_slash_size: f64,
    theme: &Theme,
) {
    configure_broken_axes_impl(axes, segments, diagonal_slash_size, theme, false);
}

#[inline]
fn lerp_safe(v0: f64, v1: f64, t: f64) -> f64 {
    let d = v1 - v0;
    if d.is_finite() {
        v0 + t * d
    } else {
        (1.0 - t) * v0 + t * v1
    }
}

/// 1D parametric clipping of line segment `(x0, y0) -> (x1, y1)` against the
/// closed X-interval `[a, b]` (with `a <= b`).
///
/// Returns `(t_enter, t_exit, x_enter, y_enter, x_exit, y_exit)` when the edge
/// intersects `[a, b]`, snapping exact boundary crossings to `a` or `b`.
fn clip_edge_to_x_interval(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    a: f64,
    b: f64,
) -> Option<(f64, f64, f64, f64, f64, f64)> {
    if x0.max(x1) < a || x0.min(x1) > b {
        return None;
    }

    if x0 == x1 {
        return Some((0.0, 1.0, x0, y0, x1, y1));
    }

    let dx = x1 - x0;
    let da = a - x0;
    let db = b - x0;
    let (t_a, t_b) = if dx.is_finite() && da.is_finite() && db.is_finite() {
        (da / dx, db / dx)
    } else {
        // Halve finite coordinates so differences cannot overflow f64 (e.g. -1e308 to +1e308).
        let x0h = 0.5 * x0;
        let dxh = 0.5 * x1 - x0h;
        ((0.5 * a - x0h) / dxh, (0.5 * b - x0h) / dxh)
    };
    let (t_min, x_min, t_max, x_max) = if x1 > x0 {
        (t_a, a, t_b, b)
    } else {
        (t_b, b, t_a, a)
    };

    let t_enter = t_min.max(0.0);
    let t_exit = t_max.min(1.0);
    if !t_enter.is_finite() || !t_exit.is_finite() || t_enter > t_exit {
        return None;
    }

    let eval_pt = |t: f64, t_bound: f64, x_bound: f64| {
        if t <= 0.0 {
            (x0, y0)
        } else if t >= 1.0 {
            (x1, y1)
        } else {
            let px = if t == t_bound {
                x_bound
            } else {
                lerp_safe(x0, x1, t)
            };
            (px, lerp_safe(y0, y1, t))
        }
    };
    let (px_enter, py_enter) = eval_pt(t_enter, t_min, x_min);
    let (px_exit, py_exit) = eval_pt(t_exit, t_max, x_max);

    Some((t_enter, t_exit, px_enter, py_enter, px_exit, py_exit))
}

/// Split a polyline `(x, y)` across each [`AxisSegment`] along the X coordinate,
/// inserting linearly interpolated boundary points wherever the curve crosses a
/// segment boundary so lines terminate cleanly at each break.
///
/// - Works identically for ascending and descending [`AxisSegment`] definitions
///   and for ascending, descending, or non-monotonic input `x` series.
/// - Handles single edges that span completely across a segment.
/// - Inserts `(NaN, NaN)` separators if a curve leaves and re-enters the same
///   segment (or crosses an input `NaN`/`Inf`) so disconnected branches are never
///   joined by spurious straight lines.
/// - Returns one `(Vec<f64>, Vec<f64>)` per segment in the same order as `segments`.
pub fn split_xy_into_segments(
    x: &[f64],
    y: &[f64],
    segments: &[AxisSegment],
) -> Vec<(Vec<f64>, Vec<f64>)> {
    let m = x.len().min(y.len());
    let mut out = Vec::with_capacity(segments.len());

    for seg in segments {
        let Some((a, b)) = seg.ordered_bounds() else {
            out.push((Vec::new(), Vec::new()));
            continue;
        };
        if m == 0 {
            out.push((Vec::new(), Vec::new()));
            continue;
        }

        let mut sx = Vec::new();
        let mut sy = Vec::new();
        let mut in_run = false;

        let push_separator_if_needed = |sx: &mut Vec<f64>, sy: &mut Vec<f64>| {
            if !sx.is_empty() && !sx.last().is_some_and(|v| v.is_nan()) {
                sx.push(f64::NAN);
                sy.push(f64::NAN);
            }
        };

        for i in 0..m {
            let finite_cur = x[i].is_finite() && y[i].is_finite();
            if !finite_cur {
                in_run = false;
                continue;
            }

            // Preserve isolated single finite points surrounded by non-finite entries.
            let prev_finite = i > 0 && x[i - 1].is_finite() && y[i - 1].is_finite();
            let next_finite = i + 1 < m && x[i + 1].is_finite() && y[i + 1].is_finite();
            if !prev_finite && !next_finite {
                if x[i] >= a && x[i] <= b {
                    push_separator_if_needed(&mut sx, &mut sy);
                    sx.push(x[i]);
                    sy.push(y[i]);
                }
                in_run = false;
                continue;
            }

            if !next_finite {
                in_run = false;
                continue;
            }

            let (x0, y0) = (x[i], y[i]);
            let (x1, y1) = (x[i + 1], y[i + 1]);

            if let Some((t_enter, t_exit, px_enter, py_enter, px_exit, py_exit)) =
                clip_edge_to_x_interval(x0, y0, x1, y1, a, b)
            {
                if !in_run || t_enter > 0.0 {
                    push_separator_if_needed(&mut sx, &mut sy);
                    sx.push(px_enter);
                    sy.push(py_enter);
                }
                if t_exit > t_enter || px_exit != px_enter || py_exit != py_enter {
                    sx.push(px_exit);
                    sy.push(py_exit);
                }
                in_run = t_exit >= 1.0;
            } else {
                in_run = false;
            }
        }

        out.push((sx, sy));
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{FigureSpec, GridCell};

    fn assert_close(a: f64, b: f64, tol: f64) {
        assert!(
            (a - b).abs() <= tol,
            "expected {a} to be within {tol} of {b} (diff = {})",
            (a - b).abs()
        );
    }

    #[test]
    fn segment_ratios_proportional_and_explicit_weights() {
        // Ascending proportional spans: 10 and 30 -> 0.25 and 0.75.
        let segs = [AxisSegment::new(0.0, 10.0), AxisSegment::new(50.0, 80.0)];
        let ratios = compute_segment_ratios(&segs);
        assert_eq!(ratios.len(), 2);
        assert_close(ratios[0], 0.25, 1e-12);
        assert_close(ratios[1], 0.75, 1e-12);

        // Descending IR split-scale with explicit 1:2 weights for fingerprint expansion.
        let ir = [
            AxisSegment::new(4000.0, 2000.0).with_weight(1.0),
            AxisSegment::new(2000.0, 400.0).with_weight(2.0),
        ];
        let ir_ratios = compute_segment_ratios(&ir);
        assert_eq!(ir_ratios.len(), 2);
        assert_close(ir_ratios[0], 1.0 / 3.0, 1e-12);
        assert_close(ir_ratios[1], 2.0 / 3.0, 1e-12);
        assert!(ir[0].is_descending());
        assert!(ir[1].is_descending());

        // Proportional descending IR without explicit weights: spans 2000 and 1600 -> 5/9, 4/9.
        let ir_prop = [
            AxisSegment::new(4000.0, 2000.0),
            AxisSegment::new(2000.0, 400.0),
        ];
        let prop_ratios = compute_segment_ratios(&ir_prop);
        assert_close(prop_ratios[0], 2000.0 / 3600.0, 1e-12);
        assert_close(prop_ratios[1], 1600.0 / 3600.0, 1e-12);
    }

    #[test]
    fn segment_ratios_handles_edge_and_invalid_inputs() {
        assert!(compute_segment_ratios(&[]).is_empty());
        assert_eq!(
            compute_segment_ratios(&[AxisSegment::new(0.0, 5.0)]),
            vec![1.0]
        );

        // NaN, Inf, zero-span, and negative weights must still yield finite positive ratios summing to 1.
        let bad = [
            AxisSegment {
                lo: f64::NAN,
                hi: 10.0,
                weight: Some(-1.0),
            },
            AxisSegment {
                lo: 5.0,
                hi: 5.0,
                weight: Some(f64::INFINITY),
            },
            AxisSegment {
                lo: 0.0,
                hi: 10.0,
                weight: None,
            },
        ];
        let ratios = compute_segment_ratios(&bad);
        assert_eq!(ratios.len(), 3);
        assert!(ratios.iter().all(|r| r.is_finite() && *r > 0.0));
        assert_close(ratios.iter().sum(), 1.0, 1e-12);
    }

    #[test]
    fn configure_broken_x_axes_ir_descending_and_three_segments() {
        let theme = Theme::ultraplot();
        let mut fig = FigureSpec::subplots(1, 2);
        let ir_segments = [
            AxisSegment::new(4000.0, 2000.0).with_weight(1.0),
            AxisSegment::new(2000.0, 400.0).with_weight(2.0),
        ];
        fig.grid.width_ratios = compute_segment_ratios(&ir_segments);
        configure_broken_x_axes(&mut fig.axes, &ir_segments, 0.015, &theme);

        // Limits and descending inversion.
        assert_eq!(fig.axes[0].config.xlim, Some((2000.0, 4000.0)));
        assert!(fig.axes[0].config.invert_x);
        assert_eq!(fig.axes[1].config.xlim, Some((400.0, 2000.0)));
        assert!(fig.axes[1].config.invert_x);

        // Spine hiding: interior right spine of ax0 and left spine of ax1 hidden.
        let sp0 = fig.axes[0].config.spines.expect("ax0 spines set");
        let sp1 = fig.axes[1].config.spines.expect("ax1 spines set");
        assert!(sp0.left && !sp0.right && sp0.top && sp0.bottom);
        assert!(!sp1.left && sp1.right && sp1.top && sp1.bottom);

        // Interior y-tick labels hidden on ax1, untouched on ax0.
        assert_eq!(fig.axes[0].config.y_formatter, None);
        assert_eq!(fig.axes[1].config.y_formatter, Some(FormatterSpec::Null));
        assert_eq!(fig.axes[1].config.ytick_len_pt, Some(0.0));

        // Break slash markers placed at x=1.0 on ax0 and x=0.0 on ax1 on both top & bottom spines.
        assert_eq!(fig.axes[0].annotations.len(), 2);
        assert_eq!(fig.axes[1].annotations.len(), 2);
        assert!(
            fig.axes[0]
                .annotations
                .iter()
                .all(|a| a.in_axes_fraction && a.x == 1.0 && a.text == "/")
        );
        assert!(
            fig.axes[1]
                .annotations
                .iter()
                .all(|a| a.in_axes_fraction && a.x == 0.0 && a.text == "/")
        );

        // FigureSpec remains completely valid.
        assert!(fig.validate().is_ok());

        // Three-segment ascending broken x-axis: middle panel hides BOTH left and right spines
        // and receives slashes on both sides (4 slashes total when top+bottom spines visible).
        let mut fig3 = FigureSpec::subplots(1, 3);
        let segs3 = [
            AxisSegment::new(0.0, 10.0),
            AxisSegment::new(40.0, 60.0),
            AxisSegment::new(90.0, 100.0),
        ];
        configure_broken_x_axes(&mut fig3.axes, &segs3, 8.0, &theme);
        assert!(!fig3.axes[0].config.invert_x);
        let mid_sp = fig3.axes[1].config.spines.expect("mid spines set");
        assert!(!mid_sp.left && !mid_sp.right && mid_sp.top && mid_sp.bottom);
        assert_eq!(fig3.axes[1].annotations.len(), 4);
        assert_eq!(fig3.axes[1].config.y_formatter, Some(FormatterSpec::Null));
        assert_eq!(fig3.axes[2].config.y_formatter, Some(FormatterSpec::Null));
    }

    #[test]
    fn configure_broken_x_respects_minimal_spines_and_zero_slash() {
        let theme = Theme::nature_minimal();
        let mut axes = vec![
            AxesSpec::new(
                0,
                GridCell {
                    row: 0,
                    col: 0,
                    rowspan: 1,
                    colspan: 1,
                },
            ),
            AxesSpec::new(
                1,
                GridCell {
                    row: 0,
                    col: 1,
                    rowspan: 1,
                    colspan: 1,
                },
            ),
        ];
        let segs = [AxisSegment::new(0.0, 5.0), AxisSegment::new(20.0, 25.0)];
        configure_broken_x_axes(&mut axes, &segs, 0.02, &theme);

        // nature_minimal has top=false, right=false -> only 1 slash per side (bottom spine only).
        assert_eq!(axes[0].annotations.len(), 1);
        assert_eq!(axes[0].annotations[0].y, 0.0);
        assert_eq!(axes[1].annotations.len(), 1);
        assert_eq!(axes[1].annotations[0].y, 0.0);

        // Zero or NaN slash size adds no slash markers.
        let mut axes_no_slash = vec![
            AxesSpec::new(
                0,
                GridCell {
                    row: 0,
                    col: 0,
                    rowspan: 1,
                    colspan: 1,
                },
            ),
            AxesSpec::new(
                1,
                GridCell {
                    row: 0,
                    col: 1,
                    rowspan: 1,
                    colspan: 1,
                },
            ),
        ];
        configure_broken_x_axes(&mut axes_no_slash, &segs, f64::NAN, &theme);
        assert!(axes_no_slash[0].annotations.is_empty());
        assert!(axes_no_slash[1].annotations.is_empty());
    }

    #[test]
    fn configure_broken_y_axes_spines_ticks_and_slashes() {
        let theme = Theme::ultraplot();
        let mut fig = FigureSpec::subplots(3, 1);
        // Top-to-bottom segments: high outlier band, middle band, baseline band.
        let y_segs = [
            AxisSegment::new(90.0, 110.0),
            AxisSegment::new(40.0, 50.0),
            AxisSegment::new(10.0, 0.0), // descending bottom segment to test invert_y
        ];
        fig.grid.height_ratios = compute_segment_ratios(&y_segs);
        configure_broken_y_axes(&mut fig.axes, &y_segs, 0.015, &theme);

        assert_eq!(fig.axes[0].config.ylim, Some((90.0, 110.0)));
        assert!(!fig.axes[0].config.invert_y);
        assert_eq!(fig.axes[2].config.ylim, Some((0.0, 10.0)));
        assert!(fig.axes[2].config.invert_y);

        let sp0 = fig.axes[0].config.spines.expect("top spines");
        let sp1 = fig.axes[1].config.spines.expect("mid spines");
        let sp2 = fig.axes[2].config.spines.expect("bottom spines");
        assert!(sp0.top && !sp0.bottom && sp0.left && sp0.right);
        assert!(!sp1.top && !sp1.bottom && sp1.left && sp1.right);
        assert!(!sp2.top && sp2.bottom && sp2.left && sp2.right);

        // X-tick labels hidden on upper segments, preserved on bottom segment.
        assert_eq!(fig.axes[0].config.x_formatter, Some(FormatterSpec::Null));
        assert_eq!(fig.axes[1].config.x_formatter, Some(FormatterSpec::Null));
        assert_eq!(fig.axes[2].config.x_formatter, None);

        // Slashes on left & right spines along interior horizontal breaks.
        assert_eq!(fig.axes[0].annotations.len(), 2);
        assert!(
            fig.axes[0]
                .annotations
                .iter()
                .all(|a| a.in_axes_fraction && a.y == 0.0)
        );
        assert_eq!(fig.axes[1].annotations.len(), 4);
        assert_eq!(fig.axes[2].annotations.len(), 2);
        assert!(
            fig.axes[2]
                .annotations
                .iter()
                .all(|a| a.in_axes_fraction && a.y == 1.0)
        );
        assert!(fig.validate().is_ok());
    }

    #[test]
    fn split_xy_ascending_gap_interpolates_boundaries() {
        // Line y = 2x across gap (10, 20).
        let x = [0.0, 5.0, 15.0, 25.0, 30.0];
        let y = [0.0, 10.0, 30.0, 50.0, 60.0];
        let segs = [AxisSegment::new(0.0, 10.0), AxisSegment::new(20.0, 30.0)];

        let parts = split_xy_into_segments(&x, &y, &segs);
        assert_eq!(parts.len(), 2);

        let (x0, y0) = &parts[0];
        assert_eq!(x0, &vec![0.0, 5.0, 10.0]);
        assert_eq!(y0, &vec![0.0, 10.0, 20.0]);

        let (x1, y1) = &parts[1];
        assert_eq!(x1, &vec![20.0, 25.0, 30.0]);
        assert_eq!(y1, &vec![40.0, 50.0, 60.0]);
    }

    #[test]
    fn split_xy_descending_ir_split_scale_meets_at_boundary() {
        // Descending wavenumber series without an explicit sample at 2000 cm^-1.
        let wn = [4000.0, 3000.0, 2500.0, 1500.0, 400.0];
        let tr = [0.9, 0.2, 0.8, 0.4, 0.95];
        let ir = [
            AxisSegment::new(4000.0, 2000.0).with_weight(1.0),
            AxisSegment::new(2000.0, 400.0).with_weight(2.0),
        ];

        let parts = split_xy_into_segments(&wn, &tr, &ir);
        assert_eq!(parts.len(), 2);

        // Interpolated value at x = 2000 between (2500, 0.8) and (1500, 0.4) is 0.6.
        let (x_hi, y_hi) = &parts[0];
        assert_eq!(x_hi, &vec![4000.0, 3000.0, 2500.0, 2000.0]);
        assert_close(y_hi[3], 0.6, 1e-12);

        let (x_lo, y_lo) = &parts[1];
        assert_eq!(x_lo, &vec![2000.0, 1500.0, 400.0]);
        assert_close(y_lo[0], 0.6, 1e-12);
    }

    #[test]
    fn split_xy_handles_spanning_edge_reentry_and_nans() {
        // Single edge jumping completely across [20, 40].
        let parts =
            split_xy_into_segments(&[0.0, 100.0], &[0.0, 50.0], &[AxisSegment::new(20.0, 40.0)]);
        assert_eq!(parts[0].0, vec![20.0, 40.0]);
        assert_eq!(parts[0].1, vec![10.0, 20.0]);

        // Non-monotonic curve leaves [0, 10] and re-enters at a different y -> NaN break inserted.
        let x = [0.0, 5.0, 15.0, 5.0, 0.0];
        let y = [0.0, 1.0, 2.0, 3.0, 4.0];
        let reentry = split_xy_into_segments(&x, &y, &[AxisSegment::new(0.0, 10.0)]);
        let (rx, ry) = &reentry[0];
        assert_eq!(rx.len(), 7);
        assert_close(rx[0], 0.0, 1e-12);
        assert_close(rx[1], 5.0, 1e-12);
        assert_close(rx[2], 10.0, 1e-12);
        assert_close(ry[2], 1.5, 1e-12);
        assert!(rx[3].is_nan() && ry[3].is_nan());
        assert_close(rx[4], 10.0, 1e-12);
        assert_close(ry[4], 2.5, 1e-12);
        assert_close(rx[5], 5.0, 1e-12);
        assert_close(rx[6], 0.0, 1e-12);

        // Empty, NaN/Inf, mismatched lengths, and invalid segments never panic.
        let weird = split_xy_into_segments(
            &[0.0, f64::NAN, 5.0, f64::INFINITY, 8.0],
            &[1.0, 2.0, 3.0],
            &[AxisSegment::new(0.0, 10.0), AxisSegment::new(f64::NAN, 5.0)],
        );
        assert_eq!(weird.len(), 2);
        assert_eq!(weird[0].0.len(), weird[0].1.len());
        assert!(weird[1].0.is_empty());
    }

    #[test]
    fn clip_edge_overflow_safe_for_extreme_coordinates() {
        let seg = [AxisSegment::new(10.0, 20.0)];

        // Ascending edge overflowing x1 - x0 -> +inf still clips cleanly to [10, 20].
        let asc = split_xy_into_segments(&[-1e308, 1e308], &[0.0, 100.0], &seg);
        assert_eq!(asc[0].0, vec![10.0, 20.0]);
        assert_close(asc[0].1[0], 50.0, 1e-12);
        assert_close(asc[0].1[1], 50.0, 1e-12);

        // Descending extreme edge clips cleanly to [20, 10].
        let desc = split_xy_into_segments(&[1e308, -1e308], &[0.0, 100.0], &seg);
        assert_eq!(desc[0].0, vec![20.0, 10.0]);
        assert_close(desc[0].1[0], 50.0, 1e-12);
        assert_close(desc[0].1[1], 50.0, 1e-12);

        // Out-of-range extreme edge is rejected cleanly without emitting out-of-interval points.
        let outside = split_xy_into_segments(&[-1e308, -1e100], &[0.0, 10.0], &seg);
        assert!(outside[0].0.is_empty());
    }

    #[test]
    fn configure_broken_axes_hides_interior_right_and_top_ticks() {
        let theme = Theme::ultraplot();

        // Broken X with y_tick_loc = Side::Right: panel 0 has hidden interior right spine,
        // panel 1 has visible outer right spine.
        let mut fig_x = FigureSpec::subplots(1, 2);
        fig_x.axes[0].config.y_tick_loc = Some(Side::Right);
        fig_x.axes[1].config.y_tick_loc = Some(Side::Right);
        let segs_x = [AxisSegment::new(0.0, 10.0), AxisSegment::new(20.0, 30.0)];
        configure_broken_x_axes(&mut fig_x.axes, &segs_x, 0.015, &theme);
        assert_eq!(fig_x.axes[0].config.y_formatter, Some(FormatterSpec::Null));
        assert_eq!(fig_x.axes[0].config.ytick_len_pt, Some(0.0));
        assert_eq!(fig_x.axes[1].config.y_formatter, None);

        // Broken Y with x_tick_loc = Side::Top: panel 0 has visible outer top spine,
        // panel 1 has hidden interior top spine.
        let mut fig_y = FigureSpec::subplots(2, 1);
        fig_y.axes[0].config.x_tick_loc = Some(Side::Top);
        fig_y.axes[1].config.x_tick_loc = Some(Side::Top);
        let segs_y = [AxisSegment::new(80.0, 100.0), AxisSegment::new(0.0, 20.0)];
        configure_broken_y_axes(&mut fig_y.axes, &segs_y, 0.015, &theme);
        assert_eq!(fig_y.axes[0].config.x_formatter, None);
        assert_eq!(fig_y.axes[1].config.x_formatter, Some(FormatterSpec::Null));
        assert_eq!(fig_y.axes[1].config.xtick_len_pt, Some(0.0));
    }
}
