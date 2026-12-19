use megaplot_core::{
    AxesConfig, AxesProjection, AxesSpec, FigureSpec, PatchSpec, ScaleKind, SeriesSpec, ShareMode,
    compute_box_stats, compute_histogram, scale_forward, scale_inverse,
};
use megaplot_style::Theme;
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
    pub panel_bounds: Vec<ResolvedAxesBounds>,
}

/// Returns `true` when an axes contains only `Pie` series (so cartesian ticks are hidden
/// and a square plot box is enforced).
pub fn is_pie_only(ax: &AxesSpec) -> bool {
    !ax.series.is_empty() && ax.series.iter().all(|s| matches!(s, SeriesSpec::Pie { .. }))
}

/// Returns `true` when cartesian x/y tick labels should be hidden by default for this axes.
pub fn hides_cartesian_ticks(ax: &AxesSpec) -> bool {
    matches!(
        ax.projection,
        AxesProjection::Polar | AxesProjection::Geo { .. } | AxesProjection::Globe3D { .. }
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
            is_log: matches!(scale, ScaleKind::Log { .. }),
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
        if v < self.min {
            self.min = v;
        }
        if v > self.max {
            self.max = v;
        }
        self.has_data = true;
    }

    fn push_non_bar(&mut self, v: f64) {
        if !v.is_finite() || (self.is_log && v <= 0.0) {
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

fn collect_axes_raw(ax: &AxesSpec) -> RawAxesData {
    let mut x_acc = AxisAccumulator::new(&ax.config.xscale);
    let mut y_acc = AxisAccumulator::new(&ax.config.yscale);
    let mut z_acc = AxisAccumulator::new(&ax.config.zscale);
    let mut has_3d = matches!(ax.projection, AxesProjection::ThreeD(_));
    let mut has_tight_series = false;

    for s in &ax.series {
        match s {
            SeriesSpec::Line { x, y, .. } | SeriesSpec::Scatter { x, y, .. } => {
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y);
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
                    val_acc.push_slice_non_bar(&g.values);
                }
            }
            SeriesSpec::FillBetween { x, y1, y2, .. } => {
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y1);
                y_acc.push_slice_non_bar(y2);
            }
            SeriesSpec::ErrorBar { x, y, xerr, yerr, .. } => {
                let n = x.len().min(y.len());
                for i in 0..n {
                    let xv = x[i];
                    if xv.is_finite() {
                        if let Some(xe) =
                            xerr.as_ref().and_then(|v| v.get(i).copied()).filter(|v| v.is_finite())
                        {
                            x_acc.push_non_bar(xv - xe.abs());
                            x_acc.push_non_bar(xv + xe.abs());
                        } else {
                            x_acc.push_non_bar(xv);
                        }
                    }
                    let yv = y[i];
                    if yv.is_finite() {
                        if let Some(ye) =
                            yerr.as_ref().and_then(|v| v.get(i).copied()).filter(|v| v.is_finite())
                        {
                            y_acc.push_non_bar(yv - ye.abs());
                            y_acc.push_non_bar(yv + ye.abs());
                        } else {
                            y_acc.push_non_bar(yv);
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
            SeriesSpec::QuadMesh {
                x_edges, y_edges, ..
            } => {
                has_tight_series = true;
                x_acc.push_slice_non_bar(x_edges);
                y_acc.push_slice_non_bar(y_edges);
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
            PatchSpec::Circle {
                cx, cy, radius, ..
            } => {
                if cx.is_finite() && cy.is_finite() && radius.is_finite() {
                    let r = radius.abs();
                    x_acc.push_non_bar(*cx - r);
                    x_acc.push_non_bar(*cx + r);
                    y_acc.push_non_bar(*cy - r);
                    y_acc.push_non_bar(*cy + r);
                }
            }
            PatchSpec::Polygon { points, .. } => {
                for &[px, py] in points {
                    x_acc.push_non_bar(px);
                    y_acc.push_non_bar(py);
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
        && let Some((lo, hi)) = collect_axes_raw(tx).x_raw {
            x_acc.push_non_bar(lo);
            x_acc.push_non_bar(hi);
        }
    if let Some(ty) = &ax.twin_y
        && let Some((lo, hi)) = collect_axes_raw(ty).y_raw {
            y_acc.push_non_bar(lo);
            y_acc.push_non_bar(hi);
        }

    // If Categorical scale has labels and no series provided bounds, span [-0.5, N - 0.5]
    let mut x_raw = x_acc.raw_bounds();
    if x_raw.is_none()
        && let ScaleKind::Categorical(cats) = &ax.config.xscale
            && !cats.is_empty() {
                x_raw = Some((-0.5, cats.len() as f64 - 0.5));
            }
    let mut y_raw = y_acc.raw_bounds();
    if y_raw.is_none()
        && let ScaleKind::Categorical(cats) = &ax.config.yscale
            && !cats.is_empty() {
                y_raw = Some((-0.5, cats.len() as f64 - 0.5));
            }

    let anchor_x_min_zero = x_acc.has_zero_anchored_bar
        && !x_acc.has_non_bar_below_zero
        && !x_acc.is_log
        && x_raw.is_some_and(|(lo, _)| lo >= 0.0);
    let anchor_x_max_zero = x_acc.has_zero_anchored_bar
        && !x_acc.has_non_bar_above_zero
        && !x_acc.is_log
        && x_raw.is_some_and(|(_, hi)| hi <= 0.0);

    let anchor_y_min_zero = y_acc.has_zero_anchored_bar
        && !y_acc.has_non_bar_below_zero
        && !y_acc.is_log
        && y_raw.is_some_and(|(lo, _)| lo >= 0.0);
    let anchor_y_max_zero = y_acc.has_zero_anchored_bar
        && !y_acc.has_non_bar_above_zero
        && !y_acc.is_log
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
        ScaleKind::Log { .. } => (0.1, 1.0),
        ScaleKind::Categorical(cats) if !cats.is_empty() => (-0.5, cats.len() as f64 - 0.5),
        _ => (0.0, 1.0),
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
            0.5
        };
        let r_lo = scale_inverse(f_min - delta, scale);
        let r_hi = scale_inverse(f_max + delta, scale);
        return (r_lo, r_hi);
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
    let new_f_max = f_max + m_hi * span;
    let r_lo = scale_inverse(new_f_min, scale);
    let r_hi = scale_inverse(new_f_max, scale);
    if r_lo.is_finite() && r_hi.is_finite() {
        (r_lo, r_hi)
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

fn build_share_groups(
    axes: &[AxesSpec],
    mode: ShareMode,
    is_x: bool,
) -> Vec<Vec<usize>> {
    if mode == ShareMode::None {
        return axes
            .iter()
            .enumerate()
            .map(|(idx, _)| vec![idx])
            .collect();
    }

    let mut groups: Vec<(ShareGroupKey, Vec<usize>)> = Vec::new();
    for (idx, ax) in axes.iter().enumerate() {
        if !matches!(ax.projection, AxesProjection::Cartesian2D) || is_pie_only(ax) {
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

fn cells_overlap_cols(a: &AxesSpec, b: &AxesSpec) -> bool {
    a.cell.col < b.cell.col + b.cell.colspan && b.cell.col < a.cell.col + a.cell.colspan
}

fn cells_overlap_rows(a: &AxesSpec, b: &AxesSpec) -> bool {
    a.cell.row < b.cell.row + b.cell.rowspan && b.cell.row < a.cell.row + a.cell.rowspan
}

fn effective_margin(cfg: &AxesConfig, explicit: Option<f64>, default_margin: f64, tight: bool) -> f64 {
    let _ = cfg;
    match explicit {
        Some(m) => m,
        None if tight => 0.0,
        None => default_margin,
    }
}

fn resolve_polar_y_bounds(ax: &AxesSpec, raw: &RawAxesData, theme: &Theme) -> (f64, f64) {
    if let Some(ylim) = ax.config.ylim {
        return sanitize_lim(ylim);
    }
    let r_max = raw.y_raw.map(|(_, hi)| hi.max(0.0)).unwrap_or(0.0);
    if !r_max.is_finite() || r_max <= 1e-12 {
        (0.0, 1.0)
    } else {
        let margin = ax.config.margin_y.unwrap_or(theme.axes_ymargin).max(0.0);
        (0.0, r_max * (1.0 + margin))
    }
}

/// Resolve bounds for a single standalone axes (used for twin axes and attached panels).
pub fn resolve_single_axes_bounds(ax: &AxesSpec, theme: &Theme) -> ResolvedAxesBounds {
    let raw = collect_axes_raw(ax);
    let hide_ticks = hides_cartesian_ticks(ax);

    let (x_bounds, y_bounds, z_bounds) = match &ax.projection {
        AxesProjection::Polar => {
            let xb = ax.config.xlim.map(sanitize_lim).unwrap_or((0.0, TAU));
            let yb = resolve_polar_y_bounds(ax, &raw, theme);
            (xb, yb, None)
        }
        AxesProjection::Geo { projection, .. } => {
            let (xmin, xmax, ymin, ymax) = megaplot_geo::projection_bounds(*projection);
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
        AxesProjection::Cartesian2D | AxesProjection::ThreeD(_) => {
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
    let panel_bounds = ax
        .panels
        .iter()
        .map(|p| resolve_single_axes_bounds(&p.axes, theme))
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
        panel_bounds,
    }
}

/// Compute exact bounds, shared axis synchronization, and tick-label visibility for all axes.
pub fn resolve_all_bounds(spec: &FigureSpec) -> Vec<ResolvedAxesBounds> {
    let n = spec.axes.len();
    if n == 0 {
        return Vec::new();
    }

    let raw_data: Vec<RawAxesData> = spec.axes.iter().map(collect_axes_raw).collect();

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
            let margin = ax.config.margin_y.unwrap_or(spec.theme.axes_ymargin);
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
    let x_groups = build_share_groups(&spec.axes, spec.grid.share_x, true);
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
                spec.theme.axes_xmargin,
                any_data && all_tight,
            );
            let can_anchor_min = anchor_min
                && raw_union.is_some_and(|(lo, _)| lo >= 0.0)
                && group.iter().all(|&idx| {
                    raw_data[idx].x_raw.is_none_or(|(lo, _)| lo >= 0.0)
                });
            let can_anchor_max = anchor_max
                && raw_union.is_some_and(|(_, hi)| hi <= 0.0)
                && group.iter().all(|&idx| {
                    raw_data[idx].x_raw.is_none_or(|(_, hi)| hi <= 0.0)
                });

            apply_margin(raw_union, scale, margin, can_anchor_min, can_anchor_max)
        };

        for &idx in group {
            x_bounds[idx] = resolved;
        }

        // Hide interior X tick labels when shared (group.len() > 1)
        if spec.grid.share_x != ShareMode::None && group.len() > 1 {
            for &idx in group {
                let ax = &spec.axes[idx];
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

    // Resolve Y bounds & tick label visibility per shared Y group
    let y_groups = build_share_groups(&spec.axes, spec.grid.share_y, false);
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
                spec.theme.axes_ymargin,
                any_data && all_tight,
            );
            let can_anchor_min = anchor_min
                && raw_union.is_some_and(|(lo, _)| lo >= 0.0)
                && group.iter().all(|&idx| {
                    raw_data[idx].y_raw.is_none_or(|(lo, _)| lo >= 0.0)
                });
            let can_anchor_max = anchor_max
                && raw_union.is_some_and(|(_, hi)| hi <= 0.0)
                && group.iter().all(|&idx| {
                    raw_data[idx].y_raw.is_none_or(|(_, hi)| hi <= 0.0)
                });

            apply_margin(raw_union, scale, margin, can_anchor_min, can_anchor_max)
        };

        for &idx in group {
            y_bounds[idx] = resolved;
        }

        // Hide interior Y tick labels when shared (group.len() > 1)
        if spec.grid.share_y != ShareMode::None && group.len() > 1 {
            for &idx in group {
                let ax = &spec.axes[idx];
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

    // Override projection-specific bounds & tick label visibility for Polar, Geo, Globe3D, and Pie
    for i in 0..n {
        let ax = &spec.axes[i];
        match &ax.projection {
            AxesProjection::Polar => {
                x_bounds[i] = ax.config.xlim.map(sanitize_lim).unwrap_or((0.0, TAU));
                y_bounds[i] = resolve_polar_y_bounds(ax, &raw_data[i], &spec.theme);
            }
            AxesProjection::Geo { projection, .. } => {
                let (xmin, xmax, ymin, ymax) = megaplot_geo::projection_bounds(*projection);
                x_bounds[i] = ax.config.xlim.map(sanitize_lim).unwrap_or((xmin, xmax));
                y_bounds[i] = ax.config.ylim.map(sanitize_lim).unwrap_or((ymin, ymax));
            }
            AxesProjection::Globe3D { .. } => {
                x_bounds[i] = ax.config.xlim.map(sanitize_lim).unwrap_or((-1.0, 1.0));
                y_bounds[i] = ax.config.ylim.map(sanitize_lim).unwrap_or((-1.0, 1.0));
            }
            AxesProjection::Cartesian2D | AxesProjection::ThreeD(_) => {}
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
                .map(|tx| resolve_single_axes_bounds(tx, &spec.theme).y_bounds);
            let twin_y_bounds = ax
                .twin_y
                .as_deref()
                .map(|ty| resolve_single_axes_bounds(ty, &spec.theme).x_bounds);
            let panel_bounds = ax
                .panels
                .iter()
                .map(|p| resolve_single_axes_bounds(&p.axes, &spec.theme))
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
                panel_bounds,
            }
        })
        .collect()
}
