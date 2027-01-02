mod collect;
mod inbounds;
mod resolve;
#[cfg(test)]
mod tests;

pub(crate) use resolve::{cells_overlap_cols, cells_overlap_rows, resolve_all_bounds_with_theme};
pub use resolve::{resolve_all_bounds, resolve_single_axes_bounds};

/// Raw native finite `(x_bounds, y_bounds, has_tight_series)` tuple for an axes.
pub type NativeRawXyBounds = (Option<(f64, f64)>, Option<(f64, f64)>, bool);

/// Collect raw native finite data bounds `(x_bounds, y_bounds, has_tight_series)` for an axes
/// using the exact same series/patch accumulator as layout resolution (covering images, bars,
/// horizontal bars, lines, scatter, histograms, boxplots, quadmeshes, contours, etc.).
pub fn native_raw_xy_bounds(ax: &AxesSpec) -> NativeRawXyBounds {
    let raw = collect::collect_axes_raw(ax);
    (raw.x_raw, raw.y_raw, raw.has_tight_series)
}

use plotato_core::{AxesProjection, AxesSpec, ScaleKind, SeriesSpec, TickResult, TwinKind};

#[derive(Debug, Clone)]
pub struct ResolvedAxesBounds {
    pub axes_id: usize,
    pub x_bounds: (f64, f64),
    pub y_bounds: (f64, f64),
    pub z_bounds: Option<(f64, f64)>,
    pub show_x_ticklabels: bool,
    pub show_y_ticklabels: bool,
    pub twin_x_bounds: Option<(f64, f64)>,
    pub twin_y_bounds: Option<(f64, f64)>,
    pub extra_twin_bounds: Vec<(TwinKind, (f64, f64))>,
    pub panel_bounds: Vec<ResolvedAxesBounds>,
    pub inset_bounds: Vec<ResolvedAxesBounds>,
}

/// Returns `true` when an axes contains only `Pie` series (so cartesian ticks are hidden
/// and a square plot box is enforced).
pub fn is_pie_only(ax: &AxesSpec) -> bool {
    !ax.series.is_empty()
        && ax
            .series
            .iter()
            .all(|s| matches!(s, SeriesSpec::Pie { .. }))
}

/// Returns `true` when cartesian x/y tick labels should be hidden by default for this axes.
pub fn hides_cartesian_ticks(ax: &AxesSpec) -> bool {
    matches!(
        ax.projection,
        AxesProjection::Polar
            | AxesProjection::Geo { .. }
            | AxesProjection::Globe3D { .. }
            | AxesProjection::Taylor { .. }
    ) || is_pie_only(ax)
}

#[derive(Debug, Clone)]
struct AxisAccumulator {
    min: f64,
    max: f64,
    has_data: bool,
    has_zero_anchored_bar: bool,
    has_non_bar_below_zero: bool,
    has_non_bar_above_zero: bool,
    is_log: bool,
    is_logit: bool,
}

impl AxisAccumulator {
    fn new(scale: &ScaleKind) -> Self {
        Self {
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            has_data: false,
            has_zero_anchored_bar: false,
            has_non_bar_below_zero: false,
            has_non_bar_above_zero: false,
            is_log: matches!(
                scale,
                ScaleKind::Log { .. } | ScaleKind::Inverse | ScaleKind::Exp { inverse: true, .. }
            ),
            is_logit: matches!(scale, ScaleKind::Logit),
        }
    }

    #[inline]
    fn push(&mut self, v: f64) {
        if !v.is_finite() {
            return;
        }
        if self.is_log && v <= 0.0 {
            return;
        }
        if self.is_logit && !(v > 0.0 && v < 1.0) {
            return;
        }
        if v < self.min {
            self.min = v;
        }
        if v > self.max {
            self.max = v;
        }
        self.has_data = true;
    }

    #[inline]
    fn push_non_bar(&mut self, v: f64) {
        if !v.is_finite() || (self.is_log && v <= 0.0) || (self.is_logit && !(v > 0.0 && v < 1.0)) {
            return;
        }
        if v < 0.0 {
            self.has_non_bar_below_zero = true;
        }
        if v > 0.0 {
            self.has_non_bar_above_zero = true;
        }
        if v < self.min {
            self.min = v;
        }
        if v > self.max {
            self.max = v;
        }
        self.has_data = true;
    }

    fn push_slice_non_bar(&mut self, vals: &[f64]) {
        if !self.is_log && !self.is_logit {
            let mut lo = self.min;
            let mut hi = self.max;
            let mut found = false;
            for &v in vals {
                if v.is_finite() {
                    if v < lo {
                        lo = v;
                    }
                    if v > hi {
                        hi = v;
                    }
                    found = true;
                }
            }
            if found {
                self.min = lo;
                self.max = hi;
                self.has_data = true;
                if lo < 0.0 {
                    self.has_non_bar_below_zero = true;
                }
                if hi > 0.0 {
                    self.has_non_bar_above_zero = true;
                }
            }
            return;
        }
        for &v in vals {
            self.push_non_bar(v);
        }
    }

    fn raw_bounds(&self) -> Option<(f64, f64)> {
        if self.has_data && self.min.is_finite() && self.max.is_finite() {
            Some((self.min, self.max))
        } else {
            None
        }
    }
}

struct RawAxesData {
    x_raw: Option<(f64, f64)>,
    y_raw: Option<(f64, f64)>,
    z_raw: Option<(f64, f64)>,
    has_3d: bool,
    has_tight_series: bool,
    anchor_x_min_zero: bool,
    anchor_x_max_zero: bool,
    anchor_y_min_zero: bool,
    anchor_y_max_zero: bool,
}

/// Filter major and minor ticks in-place to those falling within `spine_bounds` `(lo, hi)`.
///
/// No-op when `spine_bounds` is `None` or contains non-finite values.
pub fn filter_ticks_to_spine_bounds(ticks: &mut TickResult, spine_bounds: Option<(f64, f64)>) {
    let Some((a, b)) = spine_bounds else {
        return;
    };
    if !a.is_finite() || !b.is_finite() {
        return;
    }
    let (lo, hi) = (a.min(b), a.max(b));
    let eps = ((hi - lo).abs() * 1e-9).max(1e-12);
    ticks
        .major
        .retain(|t| t.value >= lo - eps && t.value <= hi + eps);
    ticks.minor.retain(|&v| v >= lo - eps && v <= hi + eps);
}
