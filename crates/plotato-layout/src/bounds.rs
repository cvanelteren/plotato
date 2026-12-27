use plotato_core::{
    AxesConfig, AxesProjection, AxesSpec, FigureSpec, PatchSpec, ScaleKind, SeriesSpec, ShareMode,
    Side, TickResult, TwinKind, compute_box_stats, compute_histogram, scale_forward, scale_inverse,
};
use plotato_style::Theme;
use std::f64::consts::TAU;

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
        self.push(v);
    }

    fn push_slice_non_bar(&mut self, vals: &[f64]) {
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

fn collect_inbounds_y_acc(ax: &AxesSpec, x_window: (f64, f64)) -> AxisAccumulator {
    let (x_min, x_max) = (x_window.0.min(x_window.1), x_window.0.max(x_window.1));
    let mut y_acc = AxisAccumulator::new(&ax.config.yscale);

    for s in &ax.series {
        match s {
            SeriesSpec::Line {
                x,
                y,
                bounds_override,
                exclude_from_bounds,
                ..
            } => {
                if !*exclude_from_bounds {
                    if let Some((xb, yb)) = bounds_override {
                        let bx0 = xb[0].min(xb[1]);
                        let bx1 = xb[0].max(xb[1]);
                        if bx0.is_finite() && bx1.is_finite() && bx1 >= x_min && bx0 <= x_max {
                            y_acc.push_non_bar(yb[0]);
                            y_acc.push_non_bar(yb[1]);
                        }
                    } else {
                        let n = x.len().min(y.len());
                        for i in 0..n {
                            let xv = x[i];
                            if xv.is_finite() && xv >= x_min && xv <= x_max {
                                y_acc.push_non_bar(y[i]);
                            }
                        }
                    }
                }
            }
            SeriesSpec::Scatter { x, y, .. }
            | SeriesSpec::Quiver { x, y, .. }
            | SeriesSpec::HexBin { x, y, .. }
            | SeriesSpec::Barbs { x, y, .. } => {
                let n = x.len().min(y.len());
                for i in 0..n {
                    let xv = x[i];
                    if xv.is_finite() && xv >= x_min && xv <= x_max {
                        y_acc.push_non_bar(y[i]);
                    }
                }
            }
            SeriesSpec::Bar {
                positions,
                heights,
                bottoms,
                width,
                horizontal,
                ..
            } => {
                let n = positions.len().min(heights.len());
                let half_w = 0.5 * width.abs();
                if *horizontal {
                    for i in 0..n {
                        let b = bottoms
                            .as_ref()
                            .and_then(|bs| bs.get(i).copied())
                            .unwrap_or(0.0);
                        let h = heights[i];
                        if b.is_finite() && h.is_finite() {
                            let x0 = b.min(b + h);
                            let x1 = b.max(b + h);
                            if x1 >= x_min && x0 <= x_max {
                                let pos = positions[i];
                                if pos.is_finite() {
                                    y_acc.push_non_bar(pos - half_w);
                                    y_acc.push_non_bar(pos + half_w);
                                }
                            }
                        }
                    }
                } else {
                    let mut any_in = false;
                    for i in 0..n {
                        let pos = positions[i];
                        if pos.is_finite() && pos >= x_min && pos <= x_max {
                            let b = bottoms
                                .as_ref()
                                .and_then(|bs| bs.get(i).copied())
                                .unwrap_or(0.0);
                            let h = heights[i];
                            if b.is_finite() && h.is_finite() {
                                y_acc.push(b);
                                y_acc.push(b + h);
                                any_in = true;
                            }
                        }
                    }
                    if any_in && bottoms.is_none() {
                        y_acc.has_zero_anchored_bar = true;
                    }
                }
            }
            SeriesSpec::ErrorBar {
                x,
                y,
                yerr,
                yerr_low,
                ..
            } => {
                let n = x.len().min(y.len());
                for i in 0..n {
                    let xv = x[i];
                    if xv.is_finite() && xv >= x_min && xv <= x_max {
                        let yv = y[i];
                        if yv.is_finite() {
                            let y_up = yerr
                                .as_ref()
                                .and_then(|v| v.get(i).copied())
                                .filter(|v| v.is_finite() && *v >= 0.0);
                            let y_dn = match yerr_low {
                                Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                                None => y_up,
                            };
                            y_acc.push_non_bar(yv);
                            if let Some(d) = y_dn {
                                y_acc.push_non_bar(yv - d);
                            }
                            if let Some(u) = y_up {
                                y_acc.push_non_bar(yv + u);
                            }
                        }
                    }
                }
            }
            SeriesSpec::FillBetween { x, y1, y2, .. } => {
                for (i, &xv) in x.iter().enumerate() {
                    if xv.is_finite() && xv >= x_min && xv <= x_max {
                        if let Some(&v1) = y1.get(i) {
                            y_acc.push_non_bar(v1);
                        }
                        if let Some(&v2) = y2.get(i) {
                            y_acc.push_non_bar(v2);
                        }
                    }
                }
            }
            SeriesSpec::Stem { x, y, baseline, .. } => {
                let n = x.len().min(y.len());
                let mut any_in = false;
                for i in 0..n {
                    let xv = x[i];
                    if xv.is_finite() && xv >= x_min && xv <= x_max {
                        y_acc.push_non_bar(y[i]);
                        any_in = true;
                    }
                }
                if any_in {
                    y_acc.push_non_bar(*baseline);
                }
            }
            _ => {}
        }
    }

    y_acc
}

fn collect_inbounds_x_acc(ax: &AxesSpec, y_window: (f64, f64)) -> AxisAccumulator {
    let (y_min, y_max) = (y_window.0.min(y_window.1), y_window.0.max(y_window.1));
    let mut x_acc = AxisAccumulator::new(&ax.config.xscale);

    for s in &ax.series {
        match s {
            SeriesSpec::Line {
                x,
                y,
                bounds_override,
                exclude_from_bounds,
                ..
            } => {
                if !*exclude_from_bounds {
                    if let Some((xb, yb)) = bounds_override {
                        let by0 = yb[0].min(yb[1]);
                        let by1 = yb[0].max(yb[1]);
                        if by0.is_finite() && by1.is_finite() && by1 >= y_min && by0 <= y_max {
                            x_acc.push_non_bar(xb[0]);
                            x_acc.push_non_bar(xb[1]);
                        }
                    } else {
                        let n = x.len().min(y.len());
                        for i in 0..n {
                            let yv = y[i];
                            if yv.is_finite() && yv >= y_min && yv <= y_max {
                                x_acc.push_non_bar(x[i]);
                            }
                        }
                    }
                }
            }
            SeriesSpec::Scatter { x, y, .. }
            | SeriesSpec::Quiver { x, y, .. }
            | SeriesSpec::HexBin { x, y, .. }
            | SeriesSpec::Barbs { x, y, .. }
            | SeriesSpec::Stem { x, y, .. } => {
                let n = x.len().min(y.len());
                for i in 0..n {
                    let yv = y[i];
                    if yv.is_finite() && yv >= y_min && yv <= y_max {
                        x_acc.push_non_bar(x[i]);
                    }
                }
            }
            SeriesSpec::Bar {
                positions,
                heights,
                bottoms,
                width,
                horizontal,
                ..
            } => {
                let n = positions.len().min(heights.len());
                let half_w = 0.5 * width.abs();
                if *horizontal {
                    let mut any_in = false;
                    for i in 0..n {
                        let pos = positions[i];
                        if pos.is_finite() && pos >= y_min && pos <= y_max {
                            let b = bottoms
                                .as_ref()
                                .and_then(|bs| bs.get(i).copied())
                                .unwrap_or(0.0);
                            let h = heights[i];
                            if b.is_finite() && h.is_finite() {
                                x_acc.push(b);
                                x_acc.push(b + h);
                                any_in = true;
                            }
                        }
                    }
                    if any_in && bottoms.is_none() {
                        x_acc.has_zero_anchored_bar = true;
                    }
                } else {
                    for i in 0..n {
                        let b = bottoms
                            .as_ref()
                            .and_then(|bs| bs.get(i).copied())
                            .unwrap_or(0.0);
                        let h = heights[i];
                        if b.is_finite() && h.is_finite() {
                            let y0 = b.min(b + h);
                            let y1 = b.max(b + h);
                            if y1 >= y_min && y0 <= y_max {
                                let pos = positions[i];
                                if pos.is_finite() {
                                    x_acc.push_non_bar(pos - half_w);
                                    x_acc.push_non_bar(pos + half_w);
                                }
                            }
                        }
                    }
                }
            }
            SeriesSpec::ErrorBar {
                x,
                y,
                xerr,
                xerr_low,
                ..
            } => {
                let n = x.len().min(y.len());
                for i in 0..n {
                    let yv = y[i];
                    if yv.is_finite() && yv >= y_min && yv <= y_max {
                        let xv = x[i];
                        if xv.is_finite() {
                            let x_up = xerr
                                .as_ref()
                                .and_then(|v| v.get(i).copied())
                                .filter(|v| v.is_finite() && *v >= 0.0);
                            let x_dn = match xerr_low {
                                Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                                None => x_up,
                            };
                            x_acc.push_non_bar(xv);
                            if let Some(d) = x_dn {
                                x_acc.push_non_bar(xv - d);
                            }
                            if let Some(u) = x_up {
                                x_acc.push_non_bar(xv + u);
                            }
                        }
                    }
                }
            }
            SeriesSpec::FillBetween { x, y1, y2, .. } => {
                for (i, &xv) in x.iter().enumerate() {
                    if !xv.is_finite() {
                        continue;
                    }
                    let v1 = y1.get(i).copied().filter(|v| v.is_finite());
                    let v2 = y2.get(i).copied().filter(|v| v.is_finite());
                    let in_y = match (v1, v2) {
                        (Some(a), Some(b)) => a.min(b) <= y_max && a.max(b) >= y_min,
                        (Some(a), None) | (None, Some(a)) => a >= y_min && a <= y_max,
                        (None, None) => false,
                    };
                    if in_y {
                        x_acc.push_non_bar(xv);
                    }
                }
            }
            _ => {}
        }
    }

    x_acc
}

fn collect_axes_raw(ax: &AxesSpec) -> RawAxesData {
    let mut x_acc = AxisAccumulator::new(&ax.config.xscale);
    let mut y_acc = AxisAccumulator::new(&ax.config.yscale);
    let mut z_acc = AxisAccumulator::new(&ax.config.zscale);
    let mut has_3d = matches!(ax.projection, AxesProjection::ThreeD(_));
    let mut has_tight_series = false;

    for s in &ax.series {
        match s {
            SeriesSpec::Line {
                x,
                y,
                bounds_override,
                exclude_from_bounds,
                ..
            } => {
                if !*exclude_from_bounds {
                    if let Some((xb, yb)) = bounds_override {
                        x_acc.push_non_bar(xb[0]);
                        x_acc.push_non_bar(xb[1]);
                        y_acc.push_non_bar(yb[0]);
                        y_acc.push_non_bar(yb[1]);
                    } else {
                        x_acc.push_slice_non_bar(x);
                        y_acc.push_slice_non_bar(y);
                    }
                }
            }
            SeriesSpec::Scatter { x, y, .. } => {
                let n = x.len().min(y.len());
                for i in 0..n {
                    if x[i].is_finite() && y[i].is_finite() {
                        x_acc.push_non_bar(x[i]);
                        y_acc.push_non_bar(y[i]);
                    }
                }
            }
            SeriesSpec::Bar {
                positions,
                heights,
                bottoms,
                width,
                horizontal,
                ..
            } => {
                let n = positions.len().min(heights.len());
                let half_w = 0.5 * width.abs();
                let (cat_acc, val_acc) = if *horizontal {
                    (&mut y_acc, &mut x_acc)
                } else {
                    (&mut x_acc, &mut y_acc)
                };
                if bottoms.is_none() && n > 0 {
                    val_acc.has_zero_anchored_bar = true;
                }
                for i in 0..n {
                    let pos = positions[i];
                    if pos.is_finite() {
                        cat_acc.push_non_bar(pos - half_w);
                        cat_acc.push_non_bar(pos + half_w);
                    }
                    let b = bottoms
                        .as_ref()
                        .and_then(|bs| bs.get(i).copied())
                        .unwrap_or(0.0);
                    let h = heights[i];
                    if b.is_finite() && h.is_finite() {
                        val_acc.push(b);
                        val_acc.push(b + h);
                    }
                }
            }
            SeriesSpec::Histogram {
                values,
                bins,
                range,
                density,
                cumulative,
                horizontal,
                ..
            } => {
                let hist = compute_histogram(values, *bins, *range, *density, *cumulative);
                let (bin_acc, val_acc) = if *horizontal {
                    (&mut y_acc, &mut x_acc)
                } else {
                    (&mut x_acc, &mut y_acc)
                };
                if hist.edges.len() >= 2 && !hist.counts.is_empty() {
                    for &e in &hist.edges {
                        bin_acc.push_non_bar(e);
                    }
                    val_acc.push(0.0);
                    val_acc.has_zero_anchored_bar = true;
                    for &c in &hist.counts {
                        val_acc.push(c);
                    }
                }
            }
            SeriesSpec::BoxPlot {
                groups,
                positions,
                width,
                horizontal,
                show_fliers,
                ..
            } => {
                let half_w = 0.5 * width.abs();
                let (cat_acc, val_acc) = if *horizontal {
                    (&mut y_acc, &mut x_acc)
                } else {
                    (&mut x_acc, &mut y_acc)
                };
                for (i, g) in groups.iter().enumerate() {
                    let pos = positions.get(i).copied().unwrap_or(i as f64);
                    if pos.is_finite() {
                        cat_acc.push_non_bar(pos - half_w);
                        cat_acc.push_non_bar(pos + half_w);
                    }
                    if *show_fliers {
                        val_acc.push_slice_non_bar(&g.values);
                    } else if g.values.iter().any(|v| v.is_finite()) {
                        let stats = compute_box_stats(&g.values);
                        val_acc.push_non_bar(stats.min_whisker);
                        val_acc.push_non_bar(stats.max_whisker);
                    }
                }
            }
            SeriesSpec::ViolinPlot {
                groups,
                positions,
                width,
                horizontal,
                side,
                ..
            } => {
                let half_w = 0.5 * width.abs();
                let (lo_w, hi_w) = match side {
                    plotato_core::ViolinSide::Both => (half_w, half_w),
                    plotato_core::ViolinSide::Low => (half_w, 0.05 * half_w),
                    plotato_core::ViolinSide::High => (0.05 * half_w, half_w),
                };
                let (cat_acc, val_acc) = if *horizontal {
                    (&mut y_acc, &mut x_acc)
                } else {
                    (&mut x_acc, &mut y_acc)
                };
                for (i, g) in groups.iter().enumerate() {
                    let pos = positions.get(i).copied().unwrap_or(i as f64);
                    if pos.is_finite() {
                        cat_acc.push_non_bar(pos - lo_w);
                        cat_acc.push_non_bar(pos + hi_w);
                    }
                    val_acc.push_slice_non_bar(&g.values);
                }
            }
            SeriesSpec::FillBetween { x, y1, y2, .. } => {
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y1);
                y_acc.push_slice_non_bar(y2);
            }
            SeriesSpec::ErrorBar {
                x,
                y,
                xerr,
                yerr,
                xerr_low,
                yerr_low,
                ..
            } => {
                let n = x.len().min(y.len());
                for i in 0..n {
                    let xv = x[i];
                    if xv.is_finite() {
                        let x_up = xerr
                            .as_ref()
                            .and_then(|v| v.get(i).copied())
                            .filter(|v| v.is_finite() && *v >= 0.0);
                        let x_dn = match xerr_low {
                            Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                            None => x_up,
                        };
                        x_acc.push_non_bar(xv);
                        if let Some(d) = x_dn {
                            x_acc.push_non_bar(xv - d);
                        }
                        if let Some(u) = x_up {
                            x_acc.push_non_bar(xv + u);
                        }
                    }
                    let yv = y[i];
                    if yv.is_finite() {
                        let y_up = yerr
                            .as_ref()
                            .and_then(|v| v.get(i).copied())
                            .filter(|v| v.is_finite() && *v >= 0.0);
                        let y_dn = match yerr_low {
                            Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                            None => y_up,
                        };
                        y_acc.push_non_bar(yv);
                        if let Some(d) = y_dn {
                            y_acc.push_non_bar(yv - d);
                        }
                        if let Some(u) = y_up {
                            y_acc.push_non_bar(yv + u);
                        }
                    }
                }
            }
            SeriesSpec::Image {
                nrows,
                ncols,
                extent,
                ..
            } => {
                has_tight_series = true;
                if let Some([xmin, xmax, ymin, ymax]) = extent {
                    x_acc.push_non_bar(*xmin);
                    x_acc.push_non_bar(*xmax);
                    y_acc.push_non_bar(*ymin);
                    y_acc.push_non_bar(*ymax);
                } else if *ncols > 0 && *nrows > 0 {
                    x_acc.push_non_bar(-0.5);
                    x_acc.push_non_bar(*ncols as f64 - 0.5);
                    y_acc.push_non_bar(-0.5);
                    y_acc.push_non_bar(*nrows as f64 - 0.5);
                }
            }
            SeriesSpec::GeoRaster {
                x_bounds, y_bounds, ..
            } => {
                has_tight_series = true;
                x_acc.push_non_bar(x_bounds.0);
                x_acc.push_non_bar(x_bounds.1);
                y_acc.push_non_bar(y_bounds.0);
                y_acc.push_non_bar(y_bounds.1);
            }
            SeriesSpec::QuadMesh {
                x_edges, y_edges, ..
            } => {
                has_tight_series = true;
                x_acc.push_slice_non_bar(x_edges);
                y_acc.push_slice_non_bar(y_edges);
            }
            SeriesSpec::GeoMesh { lons, lats, .. } => {
                has_tight_series = true;
                x_acc.push_slice_non_bar(lons);
                y_acc.push_slice_non_bar(lats);
            }
            SeriesSpec::Contour { x, y, .. } => {
                has_tight_series = true;
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y);
            }
            SeriesSpec::Quiver { x, y, .. } => {
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y);
            }
            SeriesSpec::Surface3D { x, y, z, .. }
            | SeriesSpec::Scatter3D { x, y, z, .. }
            | SeriesSpec::Line3D { x, y, z, .. } => {
                has_3d = true;
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y);
                z_acc.push_slice_non_bar(z);
            }
            SeriesSpec::Mesh3D { vertices, .. } => {
                has_3d = true;
                for &[vx, vy, vz] in vertices {
                    x_acc.push_non_bar(vx);
                    y_acc.push_non_bar(vy);
                    z_acc.push_non_bar(vz);
                }
            }
            SeriesSpec::HexBin { x, y, .. } => {
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y);
            }
            SeriesSpec::Stem { x, y, baseline, .. } => {
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y);
                if !x.is_empty() || !y.is_empty() {
                    y_acc.push_non_bar(*baseline);
                }
            }
            SeriesSpec::Pie { .. } => {
                has_tight_series = true;
                x_acc.push_non_bar(-1.2);
                x_acc.push_non_bar(1.2);
                y_acc.push_non_bar(-1.2);
                y_acc.push_non_bar(1.2);
            }
            SeriesSpec::StreamPlot { x, y, .. } => {
                has_tight_series = true;
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y);
            }
            SeriesSpec::Barbs { x, y, .. } => {
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y);
            }
            SeriesSpec::TriColor { x, y, .. } | SeriesSpec::TriContour { x, y, .. } => {
                has_tight_series = true;
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y);
            }
        }
    }

    // Geometric patches that have explicit data extents contribute to bounds;
    // reference lines/spans and arrows do not force empty axes to collapse.
    for patch in &ax.patches {
        match patch {
            PatchSpec::Rect {
                x,
                y,
                width,
                height,
                ..
            } => {
                if x.is_finite() && width.is_finite() {
                    x_acc.push_non_bar(*x);
                    x_acc.push_non_bar(*x + *width);
                }
                if y.is_finite() && height.is_finite() {
                    y_acc.push_non_bar(*y);
                    y_acc.push_non_bar(*y + *height);
                }
            }
            PatchSpec::Circle { cx, cy, radius, .. } => {
                if cx.is_finite() && cy.is_finite() && radius.is_finite() {
                    let r = radius.abs();
                    x_acc.push_non_bar(*cx - r);
                    x_acc.push_non_bar(*cx + r);
                    y_acc.push_non_bar(*cy - r);
                    y_acc.push_non_bar(*cy + r);
                }
            }
            PatchSpec::Polygon {
                points,
                exclude_from_bounds,
                ..
            } => {
                if !*exclude_from_bounds {
                    for &[px, py] in points {
                        x_acc.push_non_bar(px);
                        y_acc.push_non_bar(py);
                    }
                }
            }
            PatchSpec::HLine { .. }
            | PatchSpec::VLine { .. }
            | PatchSpec::HSpan { .. }
            | PatchSpec::VSpan { .. }
            | PatchSpec::Arrow { .. } => {}
        }
    }

    // Twin axes share one axis with their host: include twin_x's X data and twin_y's Y data
    if let Some(tx) = &ax.twin_x
        && let Some((lo, hi)) = collect_axes_raw(tx).x_raw
    {
        x_acc.push_non_bar(lo);
        x_acc.push_non_bar(hi);
    }
    if let Some(ty) = &ax.twin_y
        && let Some((lo, hi)) = collect_axes_raw(ty).y_raw
    {
        y_acc.push_non_bar(lo);
        y_acc.push_non_bar(hi);
    }
    for twin in &ax.extra_twins {
        let kind = twin.twin_kind.unwrap_or(TwinKind::TwinX);
        let raw = collect_axes_raw(twin);
        match kind {
            TwinKind::TwinX => {
                if let Some((lo, hi)) = raw.x_raw {
                    x_acc.push_non_bar(lo);
                    x_acc.push_non_bar(hi);
                }
            }
            TwinKind::TwinY => {
                if let Some((lo, hi)) = raw.y_raw {
                    y_acc.push_non_bar(lo);
                    y_acc.push_non_bar(hi);
                }
            }
        }
    }

    // 1D inbounds auto-bounds: when one axis has explicit limits and the other is auto,
    // recompute the auto axis strictly from in-bounds points (falling back to full data if empty).
    if ax.config.inbounds {
        if let Some((xlo, xhi)) = ax.config.xlim
            && ax.config.ylim.is_none()
            && xlo.is_finite()
            && xhi.is_finite()
        {
            let y_in = collect_inbounds_y_acc(ax, (xlo, xhi));
            if y_in.raw_bounds().is_some() {
                y_acc = y_in;
            }
        } else if let Some((ylo, yhi)) = ax.config.ylim
            && ax.config.xlim.is_none()
            && ylo.is_finite()
            && yhi.is_finite()
        {
            let x_in = collect_inbounds_x_acc(ax, (ylo, yhi));
            if x_in.raw_bounds().is_some() {
                x_acc = x_in;
            }
        }
    }

    // If Categorical scale has labels and no series provided bounds, span [-0.5, N - 0.5]
    let mut x_raw = x_acc.raw_bounds();
    if x_raw.is_none()
        && let ScaleKind::Categorical(cats) = &ax.config.xscale
        && !cats.is_empty()
    {
        x_raw = Some((-0.5, cats.len() as f64 - 0.5));
    }
    let mut y_raw = y_acc.raw_bounds();
    if y_raw.is_none()
        && let ScaleKind::Categorical(cats) = &ax.config.yscale
        && !cats.is_empty()
    {
        y_raw = Some((-0.5, cats.len() as f64 - 0.5));
    }

    let anchor_x_min_zero = x_acc.has_zero_anchored_bar
        && !x_acc.has_non_bar_below_zero
        && !x_acc.is_log
        && !x_acc.is_logit
        && x_raw.is_some_and(|(lo, _)| lo >= 0.0);
    let anchor_x_max_zero = x_acc.has_zero_anchored_bar
        && !x_acc.has_non_bar_above_zero
        && !x_acc.is_log
        && !x_acc.is_logit
        && x_raw.is_some_and(|(_, hi)| hi <= 0.0);

    let anchor_y_min_zero = y_acc.has_zero_anchored_bar
        && !y_acc.has_non_bar_below_zero
        && !y_acc.is_log
        && !y_acc.is_logit
        && y_raw.is_some_and(|(lo, _)| lo >= 0.0);
    let anchor_y_max_zero = y_acc.has_zero_anchored_bar
        && !y_acc.has_non_bar_above_zero
        && !y_acc.is_log
        && !y_acc.is_logit
        && y_raw.is_some_and(|(_, hi)| hi <= 0.0);

    RawAxesData {
        x_raw,
        y_raw,
        z_raw: z_acc.raw_bounds(),
        has_3d,
        has_tight_series,
        anchor_x_min_zero,
        anchor_x_max_zero,
        anchor_y_min_zero,
        anchor_y_max_zero,
    }
}

fn default_empty_bounds(scale: &ScaleKind) -> (f64, f64) {
    match scale {
        ScaleKind::Log { .. } | ScaleKind::Inverse | ScaleKind::Exp { inverse: true, .. } => {
            (0.1, 1.0)
        }
        ScaleKind::Logit => (0.01, 0.99),
        ScaleKind::SineLat => (-90.0, 90.0),
        ScaleKind::MercatorLat { thresh } => {
            let b = if thresh.is_finite() {
                thresh.abs().clamp(1.0, 89.999)
            } else {
                85.0
            };
            (-b, b)
        }
        ScaleKind::Categorical(cats) if !cats.is_empty() => (-0.5, cats.len() as f64 - 0.5),
        ScaleKind::Linear
        | ScaleKind::Symlog { .. }
        | ScaleKind::Power { .. }
        | ScaleKind::Exp { inverse: false, .. }
        | ScaleKind::Cutoff { .. }
        | ScaleKind::Asinh { .. }
        | ScaleKind::Logicle { .. }
        | ScaleKind::Categorical(_)
        | ScaleKind::DateTime => (0.0, 1.0),
    }
}

fn clamp_scale_bounds(lo: f64, hi: f64, scale: &ScaleKind) -> (f64, f64) {
    match scale {
        ScaleKind::MercatorLat { thresh } => {
            let b = if thresh.is_finite() {
                thresh.abs().clamp(1.0, 89.999)
            } else {
                85.0
            };
            (lo.clamp(-b, b), hi.clamp(-b, b))
        }
        ScaleKind::SineLat => (lo.clamp(-90.0, 90.0), hi.clamp(-90.0, 90.0)),
        ScaleKind::Linear
        | ScaleKind::Log { .. }
        | ScaleKind::Symlog { .. }
        | ScaleKind::Categorical(_)
        | ScaleKind::DateTime
        | ScaleKind::Logit
        | ScaleKind::Power { .. }
        | ScaleKind::Inverse
        | ScaleKind::Exp { .. }
        | ScaleKind::Cutoff { .. }
        | ScaleKind::Asinh { .. }
        | ScaleKind::Logicle { .. } => (lo, hi),
    }
}

fn apply_margin(
    raw: Option<(f64, f64)>,
    scale: &ScaleKind,
    margin: f64,
    anchor_min_zero: bool,
    anchor_max_zero: bool,
) -> (f64, f64) {
    let Some((d_min, d_max)) = raw else {
        return default_empty_bounds(scale);
    };
    let (lo, hi) = (d_min.min(d_max), d_min.max(d_max));
    let f_min = scale_forward(lo, scale);
    let f_max = scale_forward(hi, scale);
    if !f_min.is_finite() || !f_max.is_finite() {
        return default_empty_bounds(scale);
    }

    let span = f_max - f_min;
    if span.abs() < 1e-12 {
        // Constant or single-point data
        if anchor_min_zero && lo.abs() < 1e-12 {
            return (0.0, 1.0);
        }
        if anchor_max_zero && hi.abs() < 1e-12 {
            return (-1.0, 0.0);
        }
        let delta = if f_min.abs() > 1e-12 {
            (0.05 * f_min.abs()).max(1e-6)
        } else {
            0.05
        };
        let adj_hi = if matches!(scale, ScaleKind::Inverse) && f_max + delta >= 0.0 {
            0.5 * f_max
        } else {
            f_max + delta
        };
        let r_lo = scale_inverse(f_min - delta, scale);
        let r_hi = scale_inverse(adj_hi, scale);
        if r_lo.is_finite() && r_hi.is_finite() {
            return clamp_scale_bounds(r_lo, r_hi, scale);
        }
        return (lo, hi);
    }

    let m = margin.max(0.0);
    let m_lo = if anchor_min_zero && lo.abs() < 1e-12 {
        0.0
    } else {
        m
    };
    let m_hi = if anchor_max_zero && hi.abs() < 1e-12 {
        0.0
    } else {
        m
    };

    let new_f_min = f_min - m_lo * span;
    let mut new_f_max = f_max + m_hi * span;
    if matches!(scale, ScaleKind::Inverse) && new_f_max >= 0.0 {
        new_f_max = 0.5 * f_max;
    }
    let r_lo = scale_inverse(new_f_min, scale);
    let r_hi = scale_inverse(new_f_max, scale);
    if r_lo.is_finite() && r_hi.is_finite() {
        clamp_scale_bounds(r_lo, r_hi, scale)
    } else {
        (lo, hi)
    }
}

fn sanitize_lim((a, b): (f64, f64)) -> (f64, f64) {
    if a.is_finite() && b.is_finite() {
        (a.min(b), a.max(b))
    } else {
        (0.0, 1.0)
    }
}

#[derive(Debug, Clone, PartialEq)]
struct ShareGroupKey {
    bucket: usize,
    scale: ScaleKind,
}

fn build_share_groups(axes: &[AxesSpec], mode: ShareMode, is_x: bool) -> Vec<Vec<usize>> {
    if mode == ShareMode::None {
        let has_explicit_groups = axes.iter().any(|ax| {
            if is_x {
                ax.share_group_x.is_some()
            } else {
                ax.share_group_y.is_some()
            }
        });
        if !has_explicit_groups {
            return axes.iter().enumerate().map(|(idx, _)| vec![idx]).collect();
        }
        let mut groups: Vec<(ShareGroupKey, Vec<usize>)> = Vec::new();
        for (idx, ax) in axes.iter().enumerate() {
            let gid = if is_x {
                ax.share_group_x
            } else {
                ax.share_group_y
            };
            let eligible = matches!(
                ax.projection,
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
            ) && !is_pie_only(ax);
            if let (Some(g), true) = (gid, eligible) {
                let scale = if is_x {
                    ax.config.xscale.clone()
                } else {
                    ax.config.yscale.clone()
                };
                let key = ShareGroupKey {
                    bucket: g as usize,
                    scale,
                };
                if let Some((_, members)) = groups.iter_mut().find(|(k, _)| k == &key) {
                    members.push(idx);
                } else {
                    groups.push((key, vec![idx]));
                }
            } else {
                groups.push((
                    ShareGroupKey {
                        bucket: usize::MAX - idx,
                        scale: ScaleKind::Linear,
                    },
                    vec![idx],
                ));
            }
        }
        return groups.into_iter().map(|(_, m)| m).collect();
    }

    let mut groups: Vec<(ShareGroupKey, Vec<usize>)> = Vec::new();
    for (idx, ax) in axes.iter().enumerate() {
        if !matches!(
            ax.projection,
            AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
        ) || is_pie_only(ax)
        {
            groups.push((
                ShareGroupKey {
                    bucket: usize::MAX - idx,
                    scale: ScaleKind::Linear,
                },
                vec![idx],
            ));
            continue;
        }
        let scale = if is_x {
            ax.config.xscale.clone()
        } else {
            ax.config.yscale.clone()
        };
        let bucket = match mode {
            ShareMode::None => unreachable!(),
            ShareMode::All => 0,
            ShareMode::Auto => {
                if is_x {
                    // Encode (col, col + colspan) uniquely
                    ax.cell.col * 100_000 + ax.cell.colspan
                } else {
                    ax.cell.row * 100_000 + ax.cell.rowspan
                }
            }
            ShareMode::Col => ax.cell.col * 100_000 + ax.cell.colspan,
            ShareMode::Row => ax.cell.row * 100_000 + ax.cell.rowspan,
        };
        let key = ShareGroupKey { bucket, scale };
        if let Some((_, members)) = groups.iter_mut().find(|(k, _)| k == &key) {
            members.push(idx);
        } else {
            groups.push((key, vec![idx]));
        }
    }
    groups.into_iter().map(|(_, m)| m).collect()
}

pub(crate) fn cells_overlap_cols(a: &AxesSpec, b: &AxesSpec) -> bool {
    a.cell.col < b.cell.col + b.cell.colspan && b.cell.col < a.cell.col + a.cell.colspan
}

pub(crate) fn cells_overlap_rows(a: &AxesSpec, b: &AxesSpec) -> bool {
    a.cell.row < b.cell.row + b.cell.rowspan && b.cell.row < a.cell.row + a.cell.rowspan
}

fn effective_margin(
    cfg: &AxesConfig,
    explicit: Option<f64>,
    default_margin: f64,
    tight: bool,
) -> f64 {
    let _ = cfg;
    match explicit {
        Some(m) => m,
        None if tight => 0.0,
        None => default_margin,
    }
}

fn resolve_polar_x_bounds(ax: &AxesSpec) -> (f64, f64) {
    if let Some(xlim) = ax.config.xlim {
        return sanitize_lim(xlim);
    }
    if let Some((t0_deg, t1_deg)) = ax.config.polar.thetalim
        && t0_deg.is_finite()
        && t1_deg.is_finite()
        && (t1_deg - t0_deg).abs() > 1e-9
    {
        return sanitize_lim((t0_deg.to_radians(), t1_deg.to_radians()));
    }
    (0.0, TAU)
}

fn resolve_polar_y_bounds(ax: &AxesSpec, raw: &RawAxesData, theme: &Theme) -> (f64, f64) {
    if let Some(ylim) = ax.config.ylim {
        return sanitize_lim(ylim);
    }
    let r_min = ax.config.polar.r0.filter(|v| v.is_finite()).unwrap_or(0.0);
    let r_max = raw.y_raw.map(|(_, hi)| hi.max(r_min)).unwrap_or(r_min);
    if !r_max.is_finite() || (r_max - r_min).abs() <= 1e-12 {
        (r_min, r_min + 1.0)
    } else {
        let margin = ax.config.margin_y.unwrap_or(theme.axes_ymargin).max(0.0);
        let span = r_max - r_min;
        (r_min, r_max + span * margin)
    }
}

/// Resolve bounds for a single standalone axes (used for twin axes and attached panels).
pub fn resolve_single_axes_bounds(ax: &AxesSpec, theme: &Theme) -> ResolvedAxesBounds {
    let raw = collect_axes_raw(ax);
    let hide_ticks = hides_cartesian_ticks(ax);

    let (x_bounds, y_bounds, z_bounds) = match &ax.projection {
        AxesProjection::Polar => {
            let xb = resolve_polar_x_bounds(ax);
            let yb = resolve_polar_y_bounds(ax, &raw, theme);
            (xb, yb, None)
        }
        AxesProjection::Geo {
            projection,
            center_lon,
            lonlim,
            latlim,
            boundinglat,
            ..
        } => {
            let (xmin, xmax, ymin, ymax) = plotato_geo::projection_extent_bounds(
                *projection,
                *center_lon,
                *lonlim,
                *latlim,
                *boundinglat,
            );
            let xb = ax.config.xlim.map(sanitize_lim).unwrap_or((xmin, xmax));
            let yb = ax.config.ylim.map(sanitize_lim).unwrap_or((ymin, ymax));
            (xb, yb, None)
        }
        AxesProjection::Globe3D { .. } => {
            let xb = ax.config.xlim.map(sanitize_lim).unwrap_or((-1.0, 1.0));
            let yb = ax.config.ylim.map(sanitize_lim).unwrap_or((-1.0, 1.0));
            let zb = Some(ax.config.zlim.map(sanitize_lim).unwrap_or((-1.0, 1.0)));
            (xb, yb, zb)
        }
        AxesProjection::Taylor {
            quadrant, std_max, ..
        } => {
            let smax = std_max
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or_else(|| {
                    let data_max = raw
                        .x_raw
                        .map(|(a, b)| a.abs().max(b.abs()))
                        .unwrap_or(0.0)
                        .max(raw.y_raw.map(|(a, b)| a.abs().max(b.abs())).unwrap_or(0.0));
                    if data_max > 0.0 { data_max * 1.15 } else { 1.5 }
                });
            let xb = ax
                .config
                .xlim
                .map(sanitize_lim)
                .unwrap_or(if *quadrant == 1 {
                    (0.0, smax)
                } else {
                    (-smax, smax)
                });
            let yb = ax
                .config
                .ylim
                .map(sanitize_lim)
                .unwrap_or(if *quadrant >= 3 {
                    (-smax, smax)
                } else {
                    (0.0, smax)
                });
            (xb, yb, None)
        }
        AxesProjection::Cartesian2D | AxesProjection::ThreeD(_) | AxesProjection::Wcs(_) => {
            let xb = if let Some(lim) = ax.config.xlim {
                sanitize_lim(lim)
            } else {
                let m = effective_margin(
                    &ax.config,
                    ax.config.margin_x,
                    theme.axes_xmargin,
                    raw.x_raw.is_some() && raw.has_tight_series,
                );
                apply_margin(
                    raw.x_raw,
                    &ax.config.xscale,
                    m,
                    raw.anchor_x_min_zero,
                    raw.anchor_x_max_zero,
                )
            };
            let yb = if let Some(lim) = ax.config.ylim {
                sanitize_lim(lim)
            } else {
                let m = effective_margin(
                    &ax.config,
                    ax.config.margin_y,
                    theme.axes_ymargin,
                    raw.y_raw.is_some() && raw.has_tight_series,
                );
                apply_margin(
                    raw.y_raw,
                    &ax.config.yscale,
                    m,
                    raw.anchor_y_min_zero,
                    raw.anchor_y_max_zero,
                )
            };
            let zb = if let Some(zlim) = ax.config.zlim {
                Some(sanitize_lim(zlim))
            } else if raw.has_3d {
                let m = ax.config.margin_y.unwrap_or(theme.axes_ymargin);
                Some(apply_margin(raw.z_raw, &ax.config.zscale, m, false, false))
            } else {
                None
            };
            (xb, yb, zb)
        }
    };

    let twin_x_bounds = ax
        .twin_x
        .as_deref()
        .map(|tx| resolve_single_axes_bounds(tx, theme).y_bounds);
    let twin_y_bounds = ax
        .twin_y
        .as_deref()
        .map(|ty| resolve_single_axes_bounds(ty, theme).x_bounds);
    let extra_twin_bounds = ax
        .extra_twins
        .iter()
        .map(|twin| {
            let kind = twin.twin_kind.unwrap_or(TwinKind::TwinX);
            let tb = resolve_single_axes_bounds(twin, theme);
            let b = match kind {
                TwinKind::TwinX => tb.y_bounds,
                TwinKind::TwinY => tb.x_bounds,
            };
            (kind, b)
        })
        .collect();
    let panel_bounds = ax
        .panels
        .iter()
        .map(|p| resolve_single_axes_bounds(&p.axes, theme))
        .collect();
    let inset_bounds = ax
        .insets
        .iter()
        .map(|ins| resolve_single_axes_bounds(&ins.axes, theme))
        .collect();

    ResolvedAxesBounds {
        axes_id: ax.id,
        x_bounds,
        y_bounds,
        z_bounds,
        show_x_ticklabels: !hide_ticks,
        show_y_ticklabels: !hide_ticks,
        twin_x_bounds,
        twin_y_bounds,
        extra_twin_bounds,
        panel_bounds,
        inset_bounds,
    }
}

/// Compute exact bounds, shared axis synchronization, and tick-label visibility for all axes.
pub fn resolve_all_bounds(spec: &FigureSpec) -> Vec<ResolvedAxesBounds> {
    let n = spec.axes.len();
    if n == 0 {
        return Vec::new();
    }
    let eff_theme = spec.effective_theme();
    let share_x_lvl = spec.grid.share_x_level.map(|l| l.min(4)).unwrap_or(
        if spec.grid.share_x == ShareMode::None {
            0
        } else {
            3
        },
    );
    let share_y_lvl = spec.grid.share_y_level.map(|l| l.min(4)).unwrap_or(
        if spec.grid.share_y == ShareMode::None {
            0
        } else {
            3
        },
    );
    let eff_share_x_mode = if share_x_lvl < 2 {
        ShareMode::None
    } else if share_x_lvl >= 4 {
        ShareMode::All
    } else if spec.grid.share_x == ShareMode::None {
        ShareMode::Auto
    } else {
        spec.grid.share_x
    };
    let eff_share_y_mode = if share_y_lvl < 2 {
        ShareMode::None
    } else if share_y_lvl >= 4 {
        ShareMode::All
    } else if spec.grid.share_y == ShareMode::None {
        ShareMode::Auto
    } else {
        spec.grid.share_y
    };

    let raw_data: Vec<RawAxesData> = spec
        .axes
        .iter()
        .map(|ax| {
            // Fast path: when all active limits are explicitly locked (e.g. during interactive
            // pan/zoom), no share group or auto-bounds pass will read `raw_data` for this axes.
            let skip_scan = match &ax.projection {
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                    ax.config.xlim.is_some() && ax.config.ylim.is_some()
                }
                AxesProjection::ThreeD(_) => {
                    ax.config.xlim.is_some() && ax.config.ylim.is_some() && ax.config.zlim.is_some()
                }
                AxesProjection::Geo { .. } | AxesProjection::Globe3D { .. } => true,
                AxesProjection::Taylor { std_max, .. } => {
                    std_max.is_some() || (ax.config.xlim.is_some() && ax.config.ylim.is_some())
                }
                AxesProjection::Polar => ax.config.ylim.is_some(),
            };
            if skip_scan {
                RawAxesData {
                    x_raw: None,
                    y_raw: None,
                    z_raw: None,
                    has_3d: matches!(ax.projection, AxesProjection::ThreeD(_)),
                    has_tight_series: false,
                    anchor_x_min_zero: false,
                    anchor_x_max_zero: false,
                    anchor_y_min_zero: false,
                    anchor_y_max_zero: false,
                }
            } else {
                collect_axes_raw(ax)
            }
        })
        .collect();

    let mut x_bounds = vec![(0.0, 1.0); n];
    let mut y_bounds = vec![(0.0, 1.0); n];
    let mut z_bounds = vec![None; n];
    let mut show_x_ticklabels = vec![true; n];
    let mut show_y_ticklabels = vec![true; n];

    // Resolve Z bounds independently (never shared in 2D grid sharing)
    for i in 0..n {
        let ax = &spec.axes[i];
        let raw = &raw_data[i];
        if matches!(ax.projection, AxesProjection::Globe3D { .. }) {
            z_bounds[i] = Some(ax.config.zlim.map(sanitize_lim).unwrap_or((-1.0, 1.0)));
        } else if let Some(zlim) = ax.config.zlim {
            z_bounds[i] = Some(sanitize_lim(zlim));
        } else if raw.has_3d {
            let margin = ax.config.margin_y.unwrap_or(eff_theme.axes_ymargin);
            z_bounds[i] = Some(apply_margin(
                raw.z_raw,
                &ax.config.zscale,
                margin,
                false,
                false,
            ));
        }
    }

    // Resolve X bounds & tick label visibility per shared X group
    let x_groups = build_share_groups(&spec.axes, eff_share_x_mode, true);
    for group in &x_groups {
        let first_ax = &spec.axes[group[0]];
        let scale = &first_ax.config.xscale;

        // Check if any axes in group specifies explicit xlim
        let mut explicit_union: Option<(f64, f64)> = None;
        for &idx in group {
            if let Some(lim) = spec.axes[idx].config.xlim {
                let s = sanitize_lim(lim);
                explicit_union = Some(match explicit_union {
                    None => s,
                    Some((lo, hi)) => (lo.min(s.0), hi.max(s.1)),
                });
            }
        }

        let resolved = if let Some(lim) = explicit_union {
            lim
        } else {
            let mut raw_union: Option<(f64, f64)> = None;
            let mut all_tight = true;
            let mut any_data = false;
            let mut anchor_min = false;
            let mut anchor_max = false;
            let mut explicit_margin: Option<f64> = None;

            for &idx in group {
                let raw = &raw_data[idx];
                let ax = &spec.axes[idx];
                if let Some(m) = ax.config.margin_x {
                    explicit_margin = Some(explicit_margin.map_or(m, |prev| prev.max(m)));
                }
                if raw.x_raw.is_some() {
                    any_data = true;
                    if !raw.has_tight_series {
                        all_tight = false;
                    }
                    if let Some((lo, hi)) = raw.x_raw {
                        raw_union = Some(match raw_union {
                            None => (lo, hi),
                            Some((ulo, uhi)) => (ulo.min(lo), uhi.max(hi)),
                        });
                    }
                    anchor_min |= raw.anchor_x_min_zero;
                    anchor_max |= raw.anchor_x_max_zero;
                } else if !raw.has_tight_series {
                    all_tight = false;
                }
            }

            let margin = effective_margin(
                &first_ax.config,
                explicit_margin,
                eff_theme.axes_xmargin,
                any_data && all_tight,
            );
            let can_anchor_min = anchor_min
                && raw_union.is_some_and(|(lo, _)| lo >= 0.0)
                && group
                    .iter()
                    .all(|&idx| raw_data[idx].x_raw.is_none_or(|(lo, _)| lo >= 0.0));
            let can_anchor_max = anchor_max
                && raw_union.is_some_and(|(_, hi)| hi <= 0.0)
                && group
                    .iter()
                    .all(|&idx| raw_data[idx].x_raw.is_none_or(|(_, hi)| hi <= 0.0));

            apply_margin(raw_union, scale, margin, can_anchor_min, can_anchor_max)
        };

        for &idx in group {
            x_bounds[idx] = resolved;
        }

        // Hide interior X tick labels when shared at level >= 3 (group.len() > 1)
        if share_x_lvl >= 3 && group.len() > 1 {
            for &idx in group {
                let ax = &spec.axes[idx];
                let eff_x_loc = match &ax.projection {
                    plotato_core::AxesProjection::Wcs(wcs) => {
                        match wcs.ticklabel_position_lon.as_deref() {
                            Some(pos) => {
                                let s = pos.trim().to_ascii_lowercase();
                                if s.contains('t') && !s.contains('b') {
                                    Some(Side::Top)
                                } else {
                                    Some(Side::Bottom)
                                }
                            }
                            None => ax.config.x_tick_loc,
                        }
                    }
                    _ => ax.config.x_tick_loc,
                };
                if eff_x_loc == Some(Side::Top) {
                    let has_above_in_group = group.iter().any(|&other_idx| {
                        if other_idx == idx {
                            return false;
                        }
                        let other = &spec.axes[other_idx];
                        other.cell.row + other.cell.rowspan <= ax.cell.row
                            && cells_overlap_cols(ax, other)
                    });
                    show_x_ticklabels[idx] = !has_above_in_group;
                } else {
                    let has_below_in_group = group.iter().any(|&other_idx| {
                        if other_idx == idx {
                            return false;
                        }
                        let other = &spec.axes[other_idx];
                        other.cell.row >= ax.cell.row + ax.cell.rowspan
                            && cells_overlap_cols(ax, other)
                    });
                    show_x_ticklabels[idx] = !has_below_in_group;
                }
            }
        }
    }

    // Resolve Y bounds & tick label visibility per shared Y group
    let y_groups = build_share_groups(&spec.axes, eff_share_y_mode, false);
    for group in &y_groups {
        let first_ax = &spec.axes[group[0]];
        let scale = &first_ax.config.yscale;

        let mut explicit_union: Option<(f64, f64)> = None;
        for &idx in group {
            if let Some(lim) = spec.axes[idx].config.ylim {
                let s = sanitize_lim(lim);
                explicit_union = Some(match explicit_union {
                    None => s,
                    Some((lo, hi)) => (lo.min(s.0), hi.max(s.1)),
                });
            }
        }

        let resolved = if let Some(lim) = explicit_union {
            lim
        } else {
            let mut raw_union: Option<(f64, f64)> = None;
            let mut all_tight = true;
            let mut any_data = false;
            let mut anchor_min = false;
            let mut anchor_max = false;
            let mut explicit_margin: Option<f64> = None;

            for &idx in group {
                let raw = &raw_data[idx];
                let ax = &spec.axes[idx];
                if let Some(m) = ax.config.margin_y {
                    explicit_margin = Some(explicit_margin.map_or(m, |prev| prev.max(m)));
                }
                if raw.y_raw.is_some() {
                    any_data = true;
                    if !raw.has_tight_series {
                        all_tight = false;
                    }
                    if let Some((lo, hi)) = raw.y_raw {
                        raw_union = Some(match raw_union {
                            None => (lo, hi),
                            Some((ulo, uhi)) => (ulo.min(lo), uhi.max(hi)),
                        });
                    }
                    anchor_min |= raw.anchor_y_min_zero;
                    anchor_max |= raw.anchor_y_max_zero;
                } else if !raw.has_tight_series {
                    all_tight = false;
                }
            }

            let margin = effective_margin(
                &first_ax.config,
                explicit_margin,
                eff_theme.axes_ymargin,
                any_data && all_tight,
            );
            let can_anchor_min = anchor_min
                && raw_union.is_some_and(|(lo, _)| lo >= 0.0)
                && group
                    .iter()
                    .all(|&idx| raw_data[idx].y_raw.is_none_or(|(lo, _)| lo >= 0.0));
            let can_anchor_max = anchor_max
                && raw_union.is_some_and(|(_, hi)| hi <= 0.0)
                && group
                    .iter()
                    .all(|&idx| raw_data[idx].y_raw.is_none_or(|(_, hi)| hi <= 0.0));

            apply_margin(raw_union, scale, margin, can_anchor_min, can_anchor_max)
        };

        for &idx in group {
            y_bounds[idx] = resolved;
        }

        // Hide interior Y tick labels when shared at level >= 3 (group.len() > 1)
        if share_y_lvl >= 3 && group.len() > 1 {
            for &idx in group {
                let ax = &spec.axes[idx];
                let eff_y_loc = match &ax.projection {
                    plotato_core::AxesProjection::Wcs(wcs) => {
                        match wcs.ticklabel_position_lat.as_deref() {
                            Some(pos) => {
                                let s = pos.trim().to_ascii_lowercase();
                                if s.contains('r') && !s.contains('l') {
                                    Some(Side::Right)
                                } else {
                                    Some(Side::Left)
                                }
                            }
                            None => ax.config.y_tick_loc,
                        }
                    }
                    _ => ax.config.y_tick_loc,
                };
                if eff_y_loc == Some(Side::Right) {
                    let has_right_in_group = group.iter().any(|&other_idx| {
                        if other_idx == idx {
                            return false;
                        }
                        let other = &spec.axes[other_idx];
                        other.cell.col >= ax.cell.col + ax.cell.colspan
                            && cells_overlap_rows(ax, other)
                    });
                    show_y_ticklabels[idx] = !has_right_in_group;
                } else {
                    let has_left_in_group = group.iter().any(|&other_idx| {
                        if other_idx == idx {
                            return false;
                        }
                        let other = &spec.axes[other_idx];
                        other.cell.col + other.cell.colspan <= ax.cell.col
                            && cells_overlap_rows(ax, other)
                    });
                    show_y_ticklabels[idx] = !has_left_in_group;
                }
            }
        }
    }

    // Override projection-specific bounds & tick label visibility for Polar, Geo, Globe3D, and Pie
    for i in 0..n {
        let ax = &spec.axes[i];
        match &ax.projection {
            AxesProjection::Polar => {
                x_bounds[i] = resolve_polar_x_bounds(ax);
                y_bounds[i] = resolve_polar_y_bounds(ax, &raw_data[i], &eff_theme);
            }
            AxesProjection::Geo {
                projection,
                center_lon,
                lonlim,
                latlim,
                boundinglat,
                ..
            } => {
                let (xmin, xmax, ymin, ymax) = plotato_geo::projection_extent_bounds(
                    *projection,
                    *center_lon,
                    *lonlim,
                    *latlim,
                    *boundinglat,
                );
                x_bounds[i] = ax.config.xlim.map(sanitize_lim).unwrap_or((xmin, xmax));
                y_bounds[i] = ax.config.ylim.map(sanitize_lim).unwrap_or((ymin, ymax));
            }
            AxesProjection::Globe3D { .. } => {
                x_bounds[i] = ax.config.xlim.map(sanitize_lim).unwrap_or((-1.0, 1.0));
                y_bounds[i] = ax.config.ylim.map(sanitize_lim).unwrap_or((-1.0, 1.0));
            }
            AxesProjection::Taylor {
                quadrant, std_max, ..
            } => {
                let raw = &raw_data[i];
                let smax = std_max
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or_else(|| {
                        let data_max = raw
                            .x_raw
                            .map(|(a, b)| a.abs().max(b.abs()))
                            .unwrap_or(0.0)
                            .max(raw.y_raw.map(|(a, b)| a.abs().max(b.abs())).unwrap_or(0.0));
                        if data_max > 0.0 { data_max * 1.15 } else { 1.5 }
                    });
                x_bounds[i] = ax
                    .config
                    .xlim
                    .map(sanitize_lim)
                    .unwrap_or(if *quadrant == 1 {
                        (0.0, smax)
                    } else {
                        (-smax, smax)
                    });
                y_bounds[i] = ax
                    .config
                    .ylim
                    .map(sanitize_lim)
                    .unwrap_or(if *quadrant >= 3 {
                        (-smax, smax)
                    } else {
                        (0.0, smax)
                    });
            }
            AxesProjection::Cartesian2D | AxesProjection::ThreeD(_) | AxesProjection::Wcs(_) => {}
        }
        if hides_cartesian_ticks(ax) {
            show_x_ticklabels[i] = false;
            show_y_ticklabels[i] = false;
        }
    }

    (0..n)
        .map(|i| {
            let ax = &spec.axes[i];
            let twin_x_bounds = ax
                .twin_x
                .as_deref()
                .map(|tx| resolve_single_axes_bounds(tx, &eff_theme).y_bounds);
            let twin_y_bounds = ax
                .twin_y
                .as_deref()
                .map(|ty| resolve_single_axes_bounds(ty, &eff_theme).x_bounds);
            let extra_twin_bounds = ax
                .extra_twins
                .iter()
                .map(|twin| {
                    let kind = twin.twin_kind.unwrap_or(TwinKind::TwinX);
                    let tb = resolve_single_axes_bounds(twin, &eff_theme);
                    let b = match kind {
                        TwinKind::TwinX => tb.y_bounds,
                        TwinKind::TwinY => tb.x_bounds,
                    };
                    (kind, b)
                })
                .collect();
            let panel_bounds = ax
                .panels
                .iter()
                .map(|p| {
                    let mut pb = resolve_single_axes_bounds(&p.axes, &eff_theme);
                    if p.share
                        && share_x_lvl > 0
                        && matches!(p.side, Side::Top | Side::Bottom)
                        && p.axes.config.xlim.is_none()
                    {
                        pb.x_bounds = x_bounds[i];
                    }
                    if p.share
                        && share_y_lvl > 0
                        && matches!(p.side, Side::Left | Side::Right)
                        && p.axes.config.ylim.is_none()
                    {
                        pb.y_bounds = y_bounds[i];
                    }
                    pb
                })
                .collect();
            let inset_bounds = ax
                .insets
                .iter()
                .map(|ins| resolve_single_axes_bounds(&ins.axes, &eff_theme))
                .collect();
            ResolvedAxesBounds {
                axes_id: ax.id,
                x_bounds: x_bounds[i],
                y_bounds: y_bounds[i],
                z_bounds: z_bounds[i],
                show_x_ticklabels: show_x_ticklabels[i],
                show_y_ticklabels: show_y_ticklabels[i],
                twin_x_bounds,
                twin_y_bounds,
                extra_twin_bounds,
                panel_bounds,
                inset_bounds,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::{AxesConfig, GridCell, StepMode};
    use plotato_style::{Color, LineStyle, MarkerShape};

    fn make_line_axes(xscale: ScaleKind, yscale: ScaleKind, x: Vec<f64>, y: Vec<f64>) -> AxesSpec {
        let mut cfg = AxesConfig::default();
        cfg.xscale = xscale;
        cfg.yscale = yscale;
        let mut ax = AxesSpec::new(
            0,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        ax.config = cfg;
        if !x.is_empty() && !y.is_empty() {
            ax.series.push(SeriesSpec::Line {
                x,
                y,
                label: None,
                color: Color::BLACK,
                linewidth: 1.45,
                linestyle: LineStyle::Solid,
                marker: MarkerShape::None,
                markersize: 4.0,
                alpha: 1.0,
                step: StepMode::None,
                zorder: 2,
                markerfacecolor: None,
                markeredgecolor: None,
                markeredgewidth: None,
                dash_pattern: None,
                dash_offset: None,
                capstyle: None,
                bounds_override: None,
                exclude_from_bounds: false,
            });
        }
        ax
    }

    #[test]
    fn new_scale_kinds_empty_and_data_bounds() {
        let theme = Theme::ultraplot();

        // Empty bounds
        let empty_logit = make_line_axes(ScaleKind::Logit, ScaleKind::Inverse, vec![], vec![]);
        let b1 = resolve_single_axes_bounds(&empty_logit, &theme);
        assert_eq!(b1.x_bounds, (0.01, 0.99));
        assert_eq!(b1.y_bounds, (0.1, 1.0));

        let empty_lats = make_line_axes(
            ScaleKind::SineLat,
            ScaleKind::MercatorLat { thresh: 85.0 },
            vec![],
            vec![],
        );
        let b2 = resolve_single_axes_bounds(&empty_lats, &theme);
        assert_eq!(b2.x_bounds, (-90.0, 90.0));
        assert_eq!(b2.y_bounds, (-85.0, 85.0));

        // Data bounds with margin stay strictly in valid scale domains
        let ax_logit_inv = make_line_axes(
            ScaleKind::Logit,
            ScaleKind::Inverse,
            vec![0.05, 0.5, 0.95],
            vec![0.1, 1.0, 100.0],
        );
        let b3 = resolve_single_axes_bounds(&ax_logit_inv, &theme);
        assert!(b3.x_bounds.0 > 0.0 && b3.x_bounds.0 < 0.05);
        assert!(b3.x_bounds.1 > 0.95 && b3.x_bounds.1 < 1.0);
        assert!(b3.y_bounds.0 > 0.0 && b3.y_bounds.0 < 0.1);
        assert!(b3.y_bounds.1 > 100.0 && b3.y_bounds.1.is_finite());

        // Power + Latitude clamping
        let ax_pow_lat = make_line_axes(
            ScaleKind::Power {
                gamma: 0.5,
                inverse: false,
            },
            ScaleKind::MercatorLat { thresh: 85.0 },
            vec![-16.0, 16.0],
            vec![-85.0, 85.0],
        );
        let b4 = resolve_single_axes_bounds(&ax_pow_lat, &theme);
        assert!(b4.x_bounds.0 < -16.0 && b4.x_bounds.1 > 16.0);
        assert!(b4.y_bounds.0 >= -85.0 && b4.y_bounds.1 <= 85.0);

        // Logicle: empty bounds and biexponential negative/zero/positive bounds
        let empty_logicle = make_line_axes(
            ScaleKind::logicle_default(),
            ScaleKind::logicle_default(),
            vec![],
            vec![],
        );
        let b5 = resolve_single_axes_bounds(&empty_logicle, &theme);
        assert_eq!(b5.x_bounds, (0.0, 1.0));
        assert_eq!(b5.y_bounds, (0.0, 1.0));

        let ax_logicle = make_line_axes(
            ScaleKind::logicle_default(),
            ScaleKind::logicle_default(),
            vec![-250.0, 0.0, 100.0, 10_000.0, 200_000.0],
            vec![-100.0, 0.0, 500.0, 50_000.0, 150_000.0],
        );
        let b6 = resolve_single_axes_bounds(&ax_logicle, &theme);
        assert!(b6.x_bounds.0.is_finite() && b6.x_bounds.0 < -250.0);
        assert!(b6.x_bounds.1.is_finite() && b6.x_bounds.1 > 200_000.0);
        assert!(b6.y_bounds.0.is_finite() && b6.y_bounds.0 < -100.0);
        assert!(b6.y_bounds.1.is_finite() && b6.y_bounds.1 > 150_000.0);
    }

    #[test]
    fn logit_bounds_ignore_boundary_and_out_of_range_values() {
        let theme = Theme::ultraplot();
        let ax = make_line_axes(
            ScaleKind::Logit,
            ScaleKind::Linear,
            vec![-0.2, 0.0, 0.2, 0.5, 0.8, 1.0, 1.5],
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let b = resolve_single_axes_bounds(&ax, &theme);
        // Should bound around interior (0.2, 0.8) with 5% margin, NOT collapse to (0.01, 0.99) or 1e-7
        assert!(
            b.x_bounds.0 > 0.10 && b.x_bounds.0 < 0.20,
            "lo={}",
            b.x_bounds.0
        );
        assert!(
            b.x_bounds.1 > 0.80 && b.x_bounds.1 < 0.90,
            "hi={}",
            b.x_bounds.1
        );

        // Only out-of-range / boundary values -> clean fallback to (0.01, 0.99)
        let ax_only_boundary = make_line_axes(
            ScaleKind::Logit,
            ScaleKind::Linear,
            vec![0.0, 1.0],
            vec![0.0, 1.0],
        );
        let b_empty = resolve_single_axes_bounds(&ax_only_boundary, &theme);
        assert_eq!(b_empty.x_bounds, (0.01, 0.99));
    }

    #[test]
    fn inbounds_clips_auto_axis_for_all_1d_series_and_falls_back() {
        let theme = Theme::ultraplot();

        // 1. Line: xlim explicit -> Y auto clipped to visible X slice
        let mut ax = make_line_axes(
            ScaleKind::Linear,
            ScaleKind::Linear,
            vec![0.0, 2.0, 3.0, 4.0, 10.0],
            vec![-100.0, 10.0, 12.0, 14.0, 500.0],
        );
        ax.config.xlim = Some((2.0, 4.0));
        ax.config.inbounds = false;
        let b_full = resolve_single_axes_bounds(&ax, &theme);
        assert!(b_full.y_bounds.0 < -100.0 && b_full.y_bounds.1 > 500.0);

        ax.config.inbounds = true;
        let b_in = resolve_single_axes_bounds(&ax, &theme);
        // Visible Y is [10, 14] with 5% margin => [9.8, 14.2]
        assert!((b_in.y_bounds.0 - 9.8).abs() < 1e-9);
        assert!((b_in.y_bounds.1 - 14.2).abs() < 1e-9);

        // Reversed xlim (4.0, 2.0) behaves identically
        ax.config.xlim = Some((4.0, 2.0));
        let b_rev = resolve_single_axes_bounds(&ax, &theme);
        assert!((b_rev.y_bounds.0 - 9.8).abs() < 1e-9);
        assert!((b_rev.y_bounds.1 - 14.2).abs() < 1e-9);

        // Empty X slice falls back safely to full Y range
        ax.config.xlim = Some((5.0, 9.0));
        let b_fallback = resolve_single_axes_bounds(&ax, &theme);
        assert_eq!(b_fallback.y_bounds, b_full.y_bounds);

        // 2. Symmetric: ylim explicit -> X auto clipped to visible Y slice
        let mut ax_sym = make_line_axes(
            ScaleKind::Linear,
            ScaleKind::Linear,
            vec![-50.0, 1.0, 3.0, 5.0, 200.0],
            vec![0.0, 10.0, 15.0, 20.0, 100.0],
        );
        ax_sym.config.ylim = Some((10.0, 20.0));
        ax_sym.config.inbounds = true;
        let b_sym = resolve_single_axes_bounds(&ax_sym, &theme);
        // Visible X is [1, 5] with 5% margin => [0.8, 5.2]
        assert!((b_sym.x_bounds.0 - 0.8).abs() < 1e-9);
        assert!((b_sym.x_bounds.1 - 5.2).abs() < 1e-9);

        // 3. ErrorBar, FillBetween, Stem, Bar
        let mut ax_eb = AxesSpec::new(
            1,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        ax_eb.config.xlim = Some((1.5, 2.5));
        ax_eb.config.inbounds = true;
        ax_eb.series.push(SeriesSpec::ErrorBar {
            x: vec![0.0, 2.0, 5.0],
            y: vec![100.0, 10.0, -100.0],
            xerr: None,
            yerr: Some(vec![1.0, 2.0, 1.0]),
            color: Color::BLACK,
            linewidth: 1.0,
            capsize: 3.0,
            xerr_low: None,
            yerr_low: None,
            ecolor: None,
            elinewidth: None,
            capthick: None,
            marker: MarkerShape::Circle,
            markersize: 4.0,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        let b_eb = resolve_single_axes_bounds(&ax_eb, &theme);
        // Visible Y is 10 +/- 2 => [8, 12] with 5% margin => [7.8, 12.2]
        assert!((b_eb.y_bounds.0 - 7.8).abs() < 1e-9);
        assert!((b_eb.y_bounds.1 - 12.2).abs() < 1e-9);

        let mut ax_fb = AxesSpec::new(
            2,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        ax_fb.config.xlim = Some((1.0, 2.0));
        ax_fb.config.inbounds = true;
        ax_fb.series.push(SeriesSpec::FillBetween {
            x: vec![0.0, 1.0, 2.0, 5.0],
            y1: vec![-50.0, 2.0, 4.0, -50.0],
            y2: vec![50.0, 6.0, 8.0, 50.0],
            color: Color::BLACK,
            alpha: 0.3,
            edgecolor: None,
            edgewidth: 0.0,
            label: None,
            hatch: plotato_style::HatchPattern::None,
            zorder: 1,
        });
        let b_fb = resolve_single_axes_bounds(&ax_fb, &theme);
        // Visible Y is [2, 8] with 5% margin => [1.7, 8.3]
        assert!((b_fb.y_bounds.0 - 1.7).abs() < 1e-9);
        assert!((b_fb.y_bounds.1 - 8.3).abs() < 1e-9);

        let mut ax_stem = AxesSpec::new(
            3,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        ax_stem.config.xlim = Some((1.0, 2.0));
        ax_stem.config.inbounds = true;
        ax_stem.series.push(SeriesSpec::Stem {
            x: vec![0.0, 1.5, 4.0],
            y: vec![99.0, 4.0, -99.0],
            baseline: 0.0,
            line_color: Color::BLACK,
            marker_color: Color::BLACK,
            linewidth: 1.0,
            markersize: 4.0,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        let b_stem = resolve_single_axes_bounds(&ax_stem, &theme);
        // Visible Y is [0, 4] with 5% margin => [-0.2, 4.2]
        assert!((b_stem.y_bounds.0 - (-0.2)).abs() < 1e-9);
        assert!((b_stem.y_bounds.1 - 4.2).abs() < 1e-9);

        let mut ax_bar = AxesSpec::new(
            4,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        ax_bar.config.xlim = Some((0.5, 2.5));
        ax_bar.config.inbounds = true;
        ax_bar.series.push(SeriesSpec::Bar {
            positions: vec![0.0, 1.0, 2.0, 3.0],
            heights: vec![100.0, 4.0, 8.0, 200.0],
            bottoms: None,
            width: 0.8,
            horizontal: false,
            color: Color::BLACK,
            edgecolor: None,
            edgewidth: 0.5,
            alpha: 1.0,
            label: None,
            category_labels: None,
            hatch: plotato_style::HatchPattern::None,
            zorder: 1,
        });
        let b_bar = resolve_single_axes_bounds(&ax_bar, &theme);
        // Zero-anchored bar on [0, 8] with 5% top margin => [0.0, 8.4]
        assert!((b_bar.y_bounds.0 - 0.0).abs() < 1e-9);
        assert!((b_bar.y_bounds.1 - 8.4).abs() < 1e-9);
    }

    #[test]
    fn filter_ticks_to_spine_bounds_clips_major_and_minor() {
        use plotato_core::Tick;

        let mut ticks = TickResult {
            major: [0.0, 1.0, 2.0, 3.0, 4.0]
                .into_iter()
                .map(|v| Tick {
                    value: v,
                    label: format!("{v}"),
                    is_major: true,
                })
                .collect(),
            minor: vec![0.5, 1.5, 2.5, 3.5],
            step: 1.0,
        };

        // None is a no-op
        filter_ticks_to_spine_bounds(&mut ticks, None);
        assert_eq!(ticks.major.len(), 5);
        assert_eq!(ticks.minor.len(), 4);

        // Clip to reversed (3.0, 1.0) -> keeps [1.0, 3.0]
        filter_ticks_to_spine_bounds(&mut ticks, Some((3.0, 1.0)));
        let major_vals: Vec<f64> = ticks.major.iter().map(|t| t.value).collect();
        assert_eq!(major_vals, vec![1.0, 2.0, 3.0]);
        assert_eq!(ticks.minor, vec![1.5, 2.5]);
    }
}
