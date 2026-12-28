//! Pure-Rust scale-aware box and lasso data-space selection engine with linked subplot support.

use plotato_core::{
    AxesProjection, AxesSpec, BrushMode, FigureSpec, ScaleKind, SeriesSpec, scale_forward,
    scale_inverse,
};
use plotato_layout::{AxesLayout, LayoutResult};

/// Minimum canvas point spacing when recording freehand lasso vertices during drag.
pub const LASSO_DECIMATION_PT: f64 = 2.0;

/// Active pointer interaction mode in the native desktop viewer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InteractionTool {
    #[default]
    PanOrbit,
    BoxSelect,
    LassoSelect,
}

/// Single data point selected by a box or lasso brush.
#[derive(Debug, Clone, PartialEq)]
pub struct SelectedDataPoint {
    pub axes_id: usize,
    pub series_index: usize,
    pub point_index: usize,
    pub x: f64,
    pub y: f64,
    pub series_label: Option<String>,
}

/// Data-space bounding box of an active selection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectionBounds {
    pub xmin: f64,
    pub xmax: f64,
    pub ymin: f64,
    pub ymax: f64,
}

/// Pure-Rust interactive box/lasso selection state, independent of GPUI display resources.
#[derive(Debug, Clone, Default)]
pub struct SelectionState {
    pub active_axes_id: Option<usize>,
    pub brush_id: String,
    pub mode: BrushMode,
    /// Draft box marquee in canvas points `(x0, y0, x1, y1)` during drag.
    pub draft_box_pt: Option<(f64, f64, f64, f64)>,
    /// Draft lasso vertices in canvas points (decimated at `>= 2.0 pt`) during drag.
    pub draft_lasso_pt: Vec<(f64, f64)>,
    /// Sorted unique selected point indices from the primary subplot.
    pub committed_indices: Vec<usize>,
    /// Concrete selected points on the primary subplot.
    pub committed_points: Vec<SelectedDataPoint>,
    /// Matching points highlighted across linked subplots when `linked == true`.
    pub linked_points: Vec<SelectedDataPoint>,
    /// Data-space bounds of the committed selection.
    pub data_bounds: Option<SelectionBounds>,
}

impl SelectionState {
    pub fn new() -> Self {
        Self {
            brush_id: "brush_0".to_string(),
            ..Self::default()
        }
    }

    pub fn is_drafting(&self) -> bool {
        self.draft_box_pt.is_some() || !self.draft_lasso_pt.is_empty()
    }

    pub fn has_selection(&self) -> bool {
        !self.committed_points.is_empty()
    }

    /// Clear all draft and committed selection state.
    pub fn clear(&mut self) {
        self.active_axes_id = None;
        self.draft_box_pt = None;
        self.draft_lasso_pt.clear();
        self.committed_indices.clear();
        self.committed_points.clear();
        self.linked_points.clear();
        self.data_bounds = None;
    }

    /// Start a box selection drag on `axes_id` at canvas point `(x_pt, y_pt)`.
    pub fn begin_box(&mut self, axes_id: usize, x_pt: f64, y_pt: f64, brush_id: impl Into<String>) {
        self.active_axes_id = Some(axes_id);
        self.brush_id = brush_id.into();
        self.mode = BrushMode::Box;
        self.draft_lasso_pt.clear();
        self.draft_box_pt = Some((x_pt, y_pt, x_pt, y_pt));
    }

    /// Update the active draft box corner during pointer drag.
    pub fn update_box(&mut self, x_pt: f64, y_pt: f64) {
        if let Some((x0, y0, _, _)) = self.draft_box_pt {
            self.draft_box_pt = Some((x0, y0, x_pt, y_pt));
        }
    }

    /// Start a lasso selection drag on `axes_id` at canvas point `(x_pt, y_pt)`.
    pub fn begin_lasso(
        &mut self,
        axes_id: usize,
        x_pt: f64,
        y_pt: f64,
        brush_id: impl Into<String>,
    ) {
        self.active_axes_id = Some(axes_id);
        self.brush_id = brush_id.into();
        self.mode = BrushMode::Lasso;
        self.draft_box_pt = None;
        self.draft_lasso_pt.clear();
        self.draft_lasso_pt.push((x_pt, y_pt));
    }

    /// Append a lasso vertex if it is at least [`LASSO_DECIMATION_PT`] away from the last vertex.
    pub fn push_lasso_point(&mut self, x_pt: f64, y_pt: f64) {
        if !x_pt.is_finite() || !y_pt.is_finite() {
            return;
        }
        if let Some(&(lx, ly)) = self.draft_lasso_pt.last()
            && (x_pt - lx).hypot(y_pt - ly) < LASSO_DECIMATION_PT
        {
            return;
        }
        self.draft_lasso_pt.push((x_pt, y_pt));
    }

    /// Commit the current draft box or lasso selection against `spec` and `layout`.
    ///
    /// Returns `true` when a valid drag gesture was evaluated (even if 0 points matched).
    pub fn commit(&mut self, spec: &FigureSpec, layout: &LayoutResult) -> bool {
        let Some(axes_id) = self.active_axes_id else {
            self.clear();
            return false;
        };
        let Some(al) = layout.axes.iter().find(|a| a.axes_id == axes_id) else {
            self.clear();
            return false;
        };
        let Some(ax) = spec.axes_ref(axes_id) else {
            self.clear();
            return false;
        };

        let (brush_id, linked, allowed_axes) = resolve_brush_config(spec, axes_id);
        self.brush_id = brush_id;

        if let Some((x0, y0, x1, y1)) = self.draft_box_pt.take() {
            let pb = al.plot_box;
            let cx0 = x0.clamp(pb.x, pb.right());
            let cx1 = x1.clamp(pb.x, pb.right());
            let cy0 = y0.clamp(pb.y, pb.bottom());
            let cy1 = y1.clamp(pb.y, pb.bottom());
            if (cx1 - cx0).abs() < 1.5 && (cy1 - cy0).abs() < 1.5 {
                self.committed_indices.clear();
                self.committed_points.clear();
                self.linked_points.clear();
                self.data_bounds = None;
                return false;
            }
            let Some((dx0, dy0)) = canvas_to_data_2d(al, ax, cx0, cy0) else {
                return false;
            };
            let Some((dx1, dy1)) = canvas_to_data_2d(al, ax, cx1, cy1) else {
                return false;
            };
            let bounds = SelectionBounds {
                xmin: dx0.min(dx1),
                xmax: dx0.max(dx1),
                ymin: dy0.min(dy1),
                ymax: dy0.max(dy1),
            };
            self.committed_indices.clear();
            self.committed_points.clear();
            for_each_selectable_point(ax, |si, label, pi, px, py| {
                if px >= bounds.xmin && px <= bounds.xmax && py >= bounds.ymin && py <= bounds.ymax
                {
                    self.committed_indices.push(pi);
                    self.committed_points.push(SelectedDataPoint {
                        axes_id,
                        series_index: si,
                        point_index: pi,
                        x: px,
                        y: py,
                        series_label: label.map(ToString::to_string),
                    });
                }
            });
            self.committed_indices.sort_unstable();
            self.committed_indices.dedup();
            self.data_bounds = Some(bounds);
            self.linked_points.clear();
            if linked {
                collect_linked_points_into(
                    spec,
                    axes_id,
                    &self.committed_indices,
                    &allowed_axes,
                    &mut self.linked_points,
                );
            }
            return true;
        }

        if !self.draft_lasso_pt.is_empty() {
            let poly = std::mem::take(&mut self.draft_lasso_pt);
            if poly.len() < 3 {
                self.committed_indices.clear();
                self.committed_points.clear();
                self.linked_points.clear();
                self.data_bounds = None;
                return false;
            }
            let mut poly_xmin = f64::INFINITY;
            let mut poly_xmax = f64::NEG_INFINITY;
            let mut poly_ymin = f64::INFINITY;
            let mut poly_ymax = f64::NEG_INFINITY;
            let mut xmin = f64::INFINITY;
            let mut xmax = f64::NEG_INFINITY;
            let mut ymin = f64::INFINITY;
            let mut ymax = f64::NEG_INFINITY;
            for &(vx, vy) in &poly {
                if vx.is_finite() && vy.is_finite() {
                    poly_xmin = poly_xmin.min(vx);
                    poly_xmax = poly_xmax.max(vx);
                    poly_ymin = poly_ymin.min(vy);
                    poly_ymax = poly_ymax.max(vy);
                }
                if let Some((dx, dy)) = canvas_to_data_2d(al, ax, vx, vy) {
                    xmin = xmin.min(dx);
                    xmax = xmax.max(dx);
                    ymin = ymin.min(dy);
                    ymax = ymax.max(dy);
                }
            }
            let data_aabb =
                if xmin.is_finite() && xmax.is_finite() && ymin.is_finite() && ymax.is_finite() {
                    Some((xmin, xmax, ymin, ymax))
                } else {
                    None
                };
            let mapper = FastCanvasMapper2D::new(al, ax);
            let poly_edges = PreparedPolygon::new(&poly);
            self.committed_indices.clear();
            self.committed_points.clear();
            if let Some(m) = mapper {
                for_each_selectable_point(ax, |si, label, pi, px, py| {
                    if let Some((dx0, dx1, dy0, dy1)) = data_aabb
                        && (px < dx0 || px > dx1 || py < dy0 || py > dy1)
                    {
                        return;
                    }
                    if let Some((sx, sy)) = m.map(px, py)
                        && sx >= poly_xmin
                        && sx <= poly_xmax
                        && sy >= poly_ymin
                        && sy <= poly_ymax
                        && poly_edges.contains(sx, sy)
                    {
                        self.committed_indices.push(pi);
                        self.committed_points.push(SelectedDataPoint {
                            axes_id,
                            series_index: si,
                            point_index: pi,
                            x: px,
                            y: py,
                            series_label: label.map(ToString::to_string),
                        });
                    }
                });
            }
            self.data_bounds = data_aabb.map(|(xmin, xmax, ymin, ymax)| SelectionBounds {
                xmin,
                xmax,
                ymin,
                ymax,
            });
            self.committed_indices.sort_unstable();
            self.committed_indices.dedup();
            self.linked_points.clear();
            if linked {
                collect_linked_points_into(
                    spec,
                    axes_id,
                    &self.committed_indices,
                    &allowed_axes,
                    &mut self.linked_points,
                );
            }
            return true;
        }

        false
    }
}

/// Convert a canvas point `(x_pt, y_pt)` inside `al.plot_box` to data coordinates `(x, y)`,
/// respecting inverted axes and arbitrary monotonic `ScaleKind`s.
pub fn canvas_to_data_2d(
    al: &AxesLayout,
    ax: &AxesSpec,
    x_pt: f64,
    y_pt: f64,
) -> Option<(f64, f64)> {
    let pb = al.plot_box;
    if pb.width <= 0.0 || pb.height <= 0.0 {
        return None;
    }
    let mut tx = (x_pt - pb.x) / pb.width;
    let mut ty = 1.0 - (y_pt - pb.y) / pb.height;
    if ax.config.invert_x {
        tx = 1.0 - tx;
    }
    if ax.config.invert_y {
        ty = 1.0 - ty;
    }
    let x_bounds = ax.config.xlim.unwrap_or(al.x_bounds);
    let y_bounds = ax.config.ylim.unwrap_or(al.y_bounds);
    let x = unnormalize_scaled(tx, x_bounds.0, x_bounds.1, &ax.config.xscale)?;
    let y = unnormalize_scaled(ty, y_bounds.0, y_bounds.1, &ax.config.yscale)?;
    Some((x, y))
}

/// Convert data coordinates `(x, y)` on `ax` to canvas points `(x_pt, y_pt)` inside `al.plot_box`.
pub fn data_to_canvas_2d(al: &AxesLayout, ax: &AxesSpec, x: f64, y: f64) -> Option<(f64, f64)> {
    let pb = al.plot_box;
    if pb.width <= 0.0 || pb.height <= 0.0 || !x.is_finite() || !y.is_finite() {
        return None;
    }
    let x_bounds = ax.config.xlim.unwrap_or(al.x_bounds);
    let y_bounds = ax.config.ylim.unwrap_or(al.y_bounds);
    let mut tx = normalize_scaled(x, x_bounds.0, x_bounds.1, &ax.config.xscale)?;
    let mut ty = normalize_scaled(y, y_bounds.0, y_bounds.1, &ax.config.yscale)?;
    if ax.config.invert_x {
        tx = 1.0 - tx;
    }
    if ax.config.invert_y {
        ty = 1.0 - ty;
    }
    let x_pt = pb.x + tx * pb.width;
    let y_pt = pb.y + (1.0 - ty) * pb.height;
    (x_pt.is_finite() && y_pt.is_finite()).then_some((x_pt, y_pt))
}

fn normalize_scaled(v: f64, min: f64, max: f64, scale: &ScaleKind) -> Option<f64> {
    let fmin = scale_forward(min, scale);
    let fmax = scale_forward(max, scale);
    let fv = scale_forward(v, scale);
    let span = fmax - fmin;
    if !fmin.is_finite() || !fmax.is_finite() || !fv.is_finite() || span.abs() < 1e-30 {
        return None;
    }
    Some((fv - fmin) / span)
}

fn unnormalize_scaled(t: f64, min: f64, max: f64, scale: &ScaleKind) -> Option<f64> {
    let fmin = scale_forward(min, scale);
    let fmax = scale_forward(max, scale);
    if !fmin.is_finite() || !fmax.is_finite() {
        return None;
    }
    let fv = fmin + t * (fmax - fmin);
    let v = scale_inverse(fv, scale);
    v.is_finite().then_some(v)
}

/// Precomputed per-axes 2D data-to-canvas transform avoiding repeated `scale_forward` calls
/// on bounds when projecting thousands of points (lasso selection, highlight overlays).
#[derive(Clone, Copy)]
pub(crate) struct FastCanvasMapper2D<'a> {
    x_fmin: f64,
    x_inv_span: f64,
    y_fmin: f64,
    y_inv_span: f64,
    x_linear: bool,
    y_linear: bool,
    xscale: &'a ScaleKind,
    yscale: &'a ScaleKind,
    x_base: f64,
    x_dir_w: f64,
    y_base: f64,
    y_dir_h: f64,
}

impl<'a> FastCanvasMapper2D<'a> {
    pub(crate) fn new(al: &AxesLayout, ax: &'a AxesSpec) -> Option<Self> {
        let pb = al.plot_box;
        if pb.width <= 0.0 || pb.height <= 0.0 {
            return None;
        }
        let x_bounds = ax.config.xlim.unwrap_or(al.x_bounds);
        let y_bounds = ax.config.ylim.unwrap_or(al.y_bounds);
        let x_fmin = scale_forward(x_bounds.0, &ax.config.xscale);
        let x_fmax = scale_forward(x_bounds.1, &ax.config.xscale);
        let y_fmin = scale_forward(y_bounds.0, &ax.config.yscale);
        let y_fmax = scale_forward(y_bounds.1, &ax.config.yscale);
        let x_span = x_fmax - x_fmin;
        let y_span = y_fmax - y_fmin;
        if !x_fmin.is_finite()
            || !x_fmax.is_finite()
            || !y_fmin.is_finite()
            || !y_fmax.is_finite()
            || x_span.abs() < 1e-30
            || y_span.abs() < 1e-30
        {
            return None;
        }
        let (x_base, x_dir_w) = if ax.config.invert_x {
            (pb.x + pb.width, -pb.width)
        } else {
            (pb.x, pb.width)
        };
        let (y_base, y_dir_h) = if ax.config.invert_y {
            (pb.y, pb.height)
        } else {
            (pb.y + pb.height, -pb.height)
        };
        Some(Self {
            x_fmin,
            x_inv_span: 1.0 / x_span,
            y_fmin,
            y_inv_span: 1.0 / y_span,
            x_linear: matches!(
                ax.config.xscale,
                ScaleKind::Linear | ScaleKind::DateTime | ScaleKind::Categorical(_)
            ),
            y_linear: matches!(
                ax.config.yscale,
                ScaleKind::Linear | ScaleKind::DateTime | ScaleKind::Categorical(_)
            ),
            xscale: &ax.config.xscale,
            yscale: &ax.config.yscale,
            x_base,
            x_dir_w,
            y_base,
            y_dir_h,
        })
    }

    #[inline]
    pub(crate) fn map(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let fx = if self.x_linear {
            x
        } else {
            scale_forward(x, self.xscale)
        };
        let fy = if self.y_linear {
            y
        } else {
            scale_forward(y, self.yscale)
        };
        if !fx.is_finite() || !fy.is_finite() {
            return None;
        }
        let x_pt = self.x_base + (fx - self.x_fmin) * self.x_inv_span * self.x_dir_w;
        let y_pt = self.y_base + (fy - self.y_fmin) * self.y_inv_span * self.y_dir_h;
        (x_pt.is_finite() && y_pt.is_finite()).then_some((x_pt, y_pt))
    }
}

struct PreparedPolygon {
    /// Precomputed non-horizontal edges `(xi, yi, yj, slope_x_per_y)` for branch-light ray-casting.
    edges: Vec<(f64, f64, f64, f64)>,
}

impl PreparedPolygon {
    fn new(poly: &[(f64, f64)]) -> Self {
        let mut edges = Vec::with_capacity(poly.len());
        let mut j = poly.len().saturating_sub(1);
        for i in 0..poly.len() {
            let (xi, yi) = poly[i];
            let (xj, yj) = poly[j];
            let denom = yj - yi;
            if denom.abs() > 1e-18 {
                edges.push((xi, yi, yj, (xj - xi) / denom));
            }
            j = i;
        }
        Self { edges }
    }

    #[inline]
    fn contains(&self, x: f64, y: f64) -> bool {
        let mut inside = false;
        for &(xi, yi, yj, slope) in &self.edges {
            if (yi > y) != (yj > y) && x < slope * (y - yi) + xi {
                inside = !inside;
            }
        }
        inside
    }
}

/// Even-odd ray-casting point-in-polygon test in 2D.
pub fn point_in_polygon(x: f64, y: f64, poly: &[(f64, f64)]) -> bool {
    if poly.len() < 3 || !x.is_finite() || !y.is_finite() {
        return false;
    }
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        let crosses = (yi > y) != (yj > y);
        if crosses {
            let denom = yj - yi;
            if denom.abs() > 1e-18 {
                let x_intersect = (xj - xi) * (y - yi) / denom + xi;
                if x < x_intersect {
                    inside = !inside;
                }
            }
        }
        j = i;
    }
    inside
}

fn resolve_brush_config(spec: &FigureSpec, axes_id: usize) -> (String, bool, Vec<usize>) {
    if let Some(ref inter) = spec.interactive
        && let Some(brush) = inter
            .brushes
            .iter()
            .find(|b| b.axes_ids.is_empty() || b.axes_ids.contains(&axes_id))
    {
        return (brush.id.clone(), brush.linked, brush.axes_ids.clone());
    }
    ("brush_0".to_string(), true, Vec::new())
}

fn collect_linked_points_into(
    spec: &FigureSpec,
    source_axes_id: usize,
    sorted_indices: &[usize],
    allowed_axes: &[usize],
    out: &mut Vec<SelectedDataPoint>,
) {
    if sorted_indices.is_empty() {
        return;
    }
    let max_idx = sorted_indices.last().copied().unwrap_or(0);
    // Use an O(1) L1-friendly bitset when max index is bounded; fall back to binary search otherwise.
    let bitset = if max_idx < 4_194_304 {
        let mut bits = vec![0u64; (max_idx >> 6) + 1];
        for &idx in sorted_indices {
            bits[idx >> 6] |= 1u64 << (idx & 63);
        }
        Some(bits)
    } else {
        None
    };

    for ax in &spec.axes {
        if ax.id == source_axes_id {
            continue;
        }
        if !matches!(
            ax.projection,
            AxesProjection::Cartesian2D | AxesProjection::Geo { .. } | AxesProjection::Wcs(_)
        ) {
            continue;
        }
        if !allowed_axes.is_empty() && !allowed_axes.contains(&ax.id) {
            continue;
        }
        for_each_selectable_point(ax, |si, label, pi, px, py| {
            let matched = match bitset.as_deref() {
                Some(bits) => pi <= max_idx && ((bits[pi >> 6] >> (pi & 63)) & 1) != 0,
                None => sorted_indices.binary_search(&pi).is_ok(),
            };
            if matched {
                out.push(SelectedDataPoint {
                    axes_id: ax.id,
                    series_index: si,
                    point_index: pi,
                    x: px,
                    y: py,
                    series_label: label.map(ToString::to_string),
                });
            }
        });
    }
}

fn for_each_selectable_point(
    ax: &AxesSpec,
    mut visit: impl FnMut(usize, Option<&str>, usize, f64, f64),
) {
    for (si, series) in ax.series.iter().enumerate() {
        match series {
            SeriesSpec::Line { x, y, label, .. }
            | SeriesSpec::Scatter { x, y, label, .. }
            | SeriesSpec::ErrorBar { x, y, label, .. }
            | SeriesSpec::Stem { x, y, label, .. } => {
                let n = x.len().min(y.len());
                for i in 0..n {
                    if x[i].is_finite() && y[i].is_finite() {
                        visit(si, label.as_deref(), i, x[i], y[i]);
                    }
                }
            }
            SeriesSpec::Bar {
                positions,
                heights,
                bottoms,
                horizontal,
                label,
                ..
            } => {
                let n = positions.len().min(heights.len());
                for i in 0..n {
                    let base = bottoms
                        .as_ref()
                        .and_then(|b| b.get(i).copied())
                        .unwrap_or(0.0);
                    let tip = base + heights[i];
                    let (px, py) = if *horizontal {
                        (tip, positions[i])
                    } else {
                        (positions[i], tip)
                    };
                    if px.is_finite() && py.is_finite() {
                        visit(si, label.as_deref(), i, px, py);
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::SelectionBrushSpec;
    use plotato_layout::solve_layout;

    #[test]
    fn box_selection_handles_linear_log_symlog_and_linked_subplots() {
        let mut fig = FigureSpec::subplots(1, 2);
        fig.add_line(
            0,
            vec![1.0, 10.0, 100.0, 1000.0],
            vec![-10.0, -1.0, 1.0, 10.0],
            Some("Left"),
        )
        .unwrap();
        fig.axes[0].config.xscale = ScaleKind::Log { base: 10.0 };
        fig.axes[0].config.yscale = ScaleKind::Symlog {
            linthresh: 1.0,
            linscale: 1.0,
            base: 10.0,
        };
        fig.axes[0].set_xlim(1.0, 1000.0).set_ylim(-10.0, 10.0);

        fig.add_line(
            1,
            vec![0.0, 1.0, 2.0, 3.0],
            vec![10.0, 20.0, 30.0, 40.0],
            Some("Right"),
        )
        .unwrap();
        fig.axes[1].set_xlim(0.0, 3.0).set_ylim(0.0, 50.0);
        fig.interactive_mut().brushes.push(SelectionBrushSpec {
            id: "main_brush".to_string(),
            linked: true,
            ..SelectionBrushSpec::default()
        });

        let layout = solve_layout(&fig).unwrap();
        let al0 = &layout.axes[0];
        let ax0 = &fig.axes[0];

        // Select points at index 1 (10, -1) and index 2 (100, 1) in log/symlog space.
        let (p0x, p0y) = data_to_canvas_2d(al0, ax0, 5.0, -2.0).unwrap();
        let (p1x, p1y) = data_to_canvas_2d(al0, ax0, 200.0, 2.0).unwrap();

        let mut sel = SelectionState::new();
        sel.begin_box(0, p0x, p0y, "main_brush");
        sel.update_box(p1x, p1y);
        assert!(sel.is_drafting());
        assert!(sel.commit(&fig, &layout));
        assert!(!sel.is_drafting());
        assert_eq!(sel.brush_id, "main_brush");
        assert_eq!(sel.committed_indices, vec![1, 2]);
        assert_eq!(sel.committed_points.len(), 2);
        assert_eq!(sel.linked_points.len(), 2);
        assert_eq!(sel.linked_points[0].axes_id, 1);
        assert_eq!(sel.linked_points[0].point_index, 1);
        assert_eq!(sel.linked_points[1].point_index, 2);
    }

    #[test]
    fn lasso_selection_decimates_vertices_and_hits_concave_polygon() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(
            0,
            vec![1.0, 5.0, 9.0, 5.0],
            vec![1.0, 5.0, 9.0, 2.0],
            Some("Pts"),
        )
        .unwrap();
        fig.axes[0].set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
        let layout = solve_layout(&fig).unwrap();
        let al = &layout.axes[0];
        let ax = &fig.axes[0];

        let mut sel = SelectionState::new();
        let verts_data = [(3.0, 3.0), (7.0, 3.0), (7.0, 7.0), (3.0, 7.0)];
        let (x0, y0) = data_to_canvas_2d(al, ax, verts_data[0].0, verts_data[0].1).unwrap();
        sel.begin_lasso(0, x0, y0, "brush_0");
        // Tiny jitter below LASSO_DECIMATION_PT is dropped
        sel.push_lasso_point(x0 + 0.5, y0 + 0.5);
        assert_eq!(sel.draft_lasso_pt.len(), 1);
        for &(vx, vy) in &verts_data[1..] {
            let (sx, sy) = data_to_canvas_2d(al, ax, vx, vy).unwrap();
            sel.push_lasso_point(sx, sy);
        }
        assert_eq!(sel.draft_lasso_pt.len(), 4);
        assert!(sel.commit(&fig, &layout));
        assert_eq!(sel.committed_indices, vec![1]);
        assert_eq!(sel.committed_points.len(), 1);
        assert!((sel.committed_points[0].x - 5.0).abs() < 1e-9);
        assert!((sel.committed_points[0].y - 5.0).abs() < 1e-9);
        assert!(sel.data_bounds.is_some());
    }
}
