//! Pure-Rust, display-independent interactive state engine for the Plotato desktop viewer.

use std::collections::VecDeque;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, SQRT_2};
use std::path::{Path, PathBuf};
use std::time::Instant;

use plotato_core::{
    AxesProjection, AxesSpec, Camera3D, FigureSpec, GeoProjection, RenderOptions, ScaleKind,
    SeriesSpec, scale_forward, scale_inverse,
};
use plotato_geo::{project_lonlat_shifted, projection_bounds};
use plotato_layout::{AxesLayout, LayoutResult, solve_layout};
use plotato_render_wgpu::RgbaImage;

use crate::WindowError;

/// Default interactive rendering DPI (200 DPI for crisp HiDPI publication text & lines).
pub const DEFAULT_VIEWER_DPI: f64 = 200.0;

/// Default maximum number of view snapshots retained in the undo/redo history stacks.
pub const DEFAULT_VIEW_HISTORY_CAP: usize = 64;

/// Default normalized screen tolerance (3% of axis span) for snapping hover tooltips to data points.
pub const DEFAULT_HOVER_SNAP_TOLERANCE: f64 = 0.03;

/// Per-axes view snapshot stored in the navigation history stack.
#[derive(Debug, Clone, PartialEq)]
pub struct AxesViewSnapshot {
    pub axes_id: usize,
    pub xlim: Option<(f64, f64)>,
    pub ylim: Option<(f64, f64)>,
    pub camera: Option<Camera3D>,
}

/// Complete figure view snapshot (all subplot limits and 3D cameras) for undo/redo navigation.
#[derive(Debug, Clone, PartialEq)]
pub struct ViewSnapshot {
    pub axes: Vec<AxesViewSnapshot>,
}

/// Nearest data point snapped to the cursor on a 2D subplot.
#[derive(Debug, Clone, PartialEq)]
pub struct HoveredPoint {
    pub axes_id: usize,
    pub series_index: usize,
    pub series_label: Option<String>,
    pub point_index: usize,
    pub x: f64,
    pub y: f64,
    /// Normalized Euclidean distance in axis-span units.
    pub normalized_distance: f64,
}

impl HoveredPoint {
    /// Format a compact HUD readout such as `Signal[2]: (2.0000, 1.8000)`.
    pub fn format_readout(&self) -> String {
        let label = self
            .series_label
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("series {}", self.series_index));
        format!(
            "{label}[{}]: ({}, {})",
            self.point_index,
            format_coord(self.x),
            format_coord(self.y)
        )
    }
}

/// Supported one-click export formats for [`ViewerState::export_current_view`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Svg,
    Pdf,
    Png,
}

impl ExportFormat {
    /// File extension (without leading dot) for this format.
    pub fn extension(self) -> &'static str {
        match self {
            Self::Svg => "svg",
            Self::Pdf => "pdf",
            Self::Png => "png",
        }
    }
}

/// Pure-Rust interactive viewer state engine.
///
/// Manages the original and modified [`FigureSpec`], cached [`LayoutResult`],
/// fast/quality GPU rendering mode, cursor readout, nearest-point hover snapping,
/// zoom/pan navigation history, 2D pan/zoom, 3D/Globe camera orbit/zoom, and
/// multi-format export without requiring a windowing display.
#[derive(Debug, Clone)]
pub struct ViewerState {
    pub original_spec: FigureSpec,
    pub current_spec: FigureSpec,
    pub layout: LayoutResult,
    pub fast_mode: bool,
    pub dpi: f64,
    pub last_render_ms: f64,
    pub status_message: Option<String>,
    pub cursor_readout: Option<String>,
    pub hovered_point: Option<HoveredPoint>,
    pub export_dir: Option<PathBuf>,
    undo_stack: VecDeque<ViewSnapshot>,
    redo_stack: VecDeque<ViewSnapshot>,
    history_cap: usize,
}

impl ViewerState {
    /// Construct a new viewer state from a [`FigureSpec`], solving its initial layout.
    pub fn new(spec: FigureSpec) -> Result<Self, WindowError> {
        let layout = solve_layout(&spec)?;
        Ok(Self {
            original_spec: spec.clone(),
            current_spec: spec,
            layout,
            fast_mode: false,
            dpi: DEFAULT_VIEWER_DPI,
            last_render_ms: 0.0,
            status_message: None,
            cursor_readout: None,
            hovered_point: None,
            export_dir: None,
            undo_stack: VecDeque::new(),
            redo_stack: VecDeque::new(),
            history_cap: DEFAULT_VIEW_HISTORY_CAP,
        })
    }

    /// Configure a custom directory for quick default exports (`plotato_export.{png,svg,pdf}`).
    pub fn with_export_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.export_dir = Some(dir.into());
        self
    }

    /// Configure the maximum number of snapshots retained in the undo/redo stacks.
    pub fn with_history_cap(mut self, cap: usize) -> Self {
        self.set_history_cap(cap);
        self
    }

    /// Update the maximum number of snapshots retained in the undo/redo stacks, trimming
    /// oldest entries if the existing stacks exceed `cap`.
    pub fn set_history_cap(&mut self, cap: usize) {
        self.history_cap = cap;
        while self.undo_stack.len() > cap {
            self.undo_stack.pop_front();
        }
        while self.redo_stack.len() > cap {
            self.redo_stack.pop_front();
        }
    }

    /// Return the configured maximum history stack size.
    pub fn history_cap(&self) -> usize {
        self.history_cap
    }

    /// Return the number of snapshots currently available for undo.
    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    /// Return the number of snapshots currently available for redo.
    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    /// Return `true` when at least one prior view can be restored with [`Self::undo_view`].
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    /// Return `true` when at least one undone view can be restored with [`Self::redo_view`].
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Capture a snapshot of all subplot view limits and 3D cameras in `current_spec`.
    pub fn capture_view_snapshot(&self) -> ViewSnapshot {
        capture_spec_snapshot(&self.current_spec)
    }

    /// Push the current view state onto the undo stack and clear the redo stack.
    ///
    /// Consecutive identical snapshots are deduplicated. When the stack reaches
    /// `history_cap`, the oldest entry is evicted.
    pub fn push_view_snapshot(&mut self) {
        let snapshot = self.capture_view_snapshot();
        self.push_snapshot_internal(snapshot);
    }

    pub(crate) fn push_snapshot_before_mutation(&mut self, snapshot: ViewSnapshot) {
        self.push_snapshot_internal(snapshot);
    }

    fn push_snapshot_internal(&mut self, snapshot: ViewSnapshot) {
        if self.history_cap == 0 {
            return;
        }
        if self.undo_stack.back() == Some(&snapshot) {
            return;
        }
        while self.undo_stack.len() >= self.history_cap {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(snapshot);
        self.redo_stack.clear();
    }

    fn apply_view_snapshot(&mut self, snapshot: &ViewSnapshot) {
        for entry in &snapshot.axes {
            let Some(ax) = self.current_spec.axes_mut(entry.axes_id) else {
                continue;
            };
            ax.config.xlim = entry.xlim;
            ax.config.ylim = entry.ylim;
            if let Some(ref cam) = entry.camera {
                match &mut ax.projection {
                    AxesProjection::ThreeD(existing)
                    | AxesProjection::Globe3D {
                        camera: existing, ..
                    } => {
                        *existing = cam.clone();
                    }
                    _ => {}
                }
            }
        }
        if let Ok(layout) = solve_layout(&self.current_spec) {
            self.layout = layout;
        }
    }

    /// Restore the most recent prior view from the undo stack, pushing the current
    /// view onto the redo stack. Returns `false` if the undo stack is empty.
    pub fn undo_view(&mut self) -> bool {
        let Some(prev) = self.undo_stack.pop_back() else {
            return false;
        };
        let current = self.capture_view_snapshot();
        if self.history_cap > 0 {
            while self.redo_stack.len() >= self.history_cap {
                self.redo_stack.pop_front();
            }
            self.redo_stack.push_back(current);
        }
        self.apply_view_snapshot(&prev);
        self.hovered_point = None;
        self.status_message = Some("View: Back".to_string());
        true
    }

    /// Re-apply the most recently undone view from the redo stack, pushing the current
    /// view back onto the undo stack. Returns `false` if the redo stack is empty.
    pub fn redo_view(&mut self) -> bool {
        let Some(next) = self.redo_stack.pop_back() else {
            return false;
        };
        let current = self.capture_view_snapshot();
        if self.history_cap > 0 {
            while self.undo_stack.len() >= self.history_cap {
                self.undo_stack.pop_front();
            }
            self.undo_stack.push_back(current);
        }
        self.apply_view_snapshot(&next);
        self.hovered_point = None;
        self.status_message = Some("View: Forward".to_string());
        true
    }

    /// Return the live cursor readout string, if the pointer is over an axes.
    pub fn cursor_readout(&self) -> Option<&str> {
        self.cursor_readout.as_deref()
    }

    /// Return the nearest snapped data point under the cursor, if any.
    pub fn hovered_point(&self) -> Option<&HoveredPoint> {
        self.hovered_point.as_ref()
    }

    /// Find the nearest data point on subplot `axes_id` within
    /// [`DEFAULT_HOVER_SNAP_TOLERANCE`] (3% of axis span) in normalized screen distance.
    ///
    /// Scans `Line`, `Scatter`, `Bar`, `ErrorBar`, and `Stem` series on the hovered subplot.
    pub fn nearest_data_point(
        &self,
        axes_id: usize,
        data_x: f64,
        data_y: f64,
        x_span: f64,
        y_span: f64,
    ) -> Option<HoveredPoint> {
        self.nearest_data_point_within(
            axes_id,
            data_x,
            data_y,
            x_span,
            y_span,
            DEFAULT_HOVER_SNAP_TOLERANCE,
        )
    }

    /// Find the nearest data point on subplot `axes_id` within `tolerance`
    /// (measured in normalized axis-span units).
    pub fn nearest_data_point_within(
        &self,
        axes_id: usize,
        data_x: f64,
        data_y: f64,
        x_span: f64,
        y_span: f64,
        tolerance: f64,
    ) -> Option<HoveredPoint> {
        if !data_x.is_finite()
            || !data_y.is_finite()
            || !x_span.is_finite()
            || !y_span.is_finite()
            || !tolerance.is_finite()
            || x_span <= 0.0
            || y_span <= 0.0
            || tolerance < 0.0
        {
            return None;
        }
        let ax = self.current_spec.axes_ref(axes_id)?;
        let mut best: Option<HoveredPoint> = None;

        let mut consider = |series_index: usize,
                            series_label: Option<&str>,
                            point_index: usize,
                            px: f64,
                            py: f64| {
            if !px.is_finite() || !py.is_finite() {
                return;
            }
            let nx = (px - data_x) / x_span;
            let ny = (py - data_y) / y_span;
            let dist = nx.hypot(ny);
            if dist <= tolerance
                && best
                    .as_ref()
                    .is_none_or(|curr| dist < curr.normalized_distance)
            {
                best = Some(HoveredPoint {
                    axes_id,
                    series_index,
                    series_label: series_label.map(|s| s.to_string()),
                    point_index,
                    x: px,
                    y: py,
                    normalized_distance: dist,
                });
            }
        };

        for (series_index, series) in ax.series.iter().enumerate() {
            match series {
                SeriesSpec::Line { x, y, label, .. }
                | SeriesSpec::Scatter { x, y, label, .. }
                | SeriesSpec::ErrorBar { x, y, label, .. }
                | SeriesSpec::Stem { x, y, label, .. } => {
                    let n = x.len().min(y.len());
                    for i in 0..n {
                        consider(series_index, label.as_deref(), i, x[i], y[i]);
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
                        consider(series_index, label.as_deref(), i, px, py);
                    }
                }
                _ => {}
            }
        }

        best
    }

    /// Return the latest human-readable status message, if any.
    pub fn status_message(&self) -> Option<&str> {
        self.status_message.as_deref()
    }

    /// Return `true` if any 2D, WCS, or Polar axes currently has grid lines enabled.
    pub fn is_grid_enabled(&self) -> bool {
        let default_2d = self.current_spec.effective_theme().axes_grid;
        self.current_spec.axes.iter().any(|ax| match ax.projection {
            AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                ax.config.grid_x.unwrap_or(default_2d) || ax.config.grid_y.unwrap_or(default_2d)
            }
            AxesProjection::Polar => {
                ax.config.grid_x.unwrap_or(true) || ax.config.grid_y.unwrap_or(true)
            }
            AxesProjection::ThreeD(_)
            | AxesProjection::Geo { .. }
            | AxesProjection::Globe3D { .. }
            | AxesProjection::Taylor { .. } => false,
        })
    }

    /// Return the active [`RenderOptions`] for interactive frames.
    pub fn render_options(&self) -> RenderOptions {
        let dpi = if self.dpi.is_finite() && self.dpi > 0.0 {
            self.dpi
        } else {
            DEFAULT_VIEWER_DPI
        };
        if self.fast_mode {
            RenderOptions::fast(dpi)
        } else {
            RenderOptions::quality(dpi)
        }
    }

    /// Human-readable active GPU backend label.
    pub fn backend_label(&self) -> &'static str {
        if self.fast_mode {
            "wgpu-fast"
        } else {
            "wgpu-quality"
        }
    }

    /// Render the current figure spec via `wgpu`, updating `layout` and `last_render_ms`.
    pub fn render_frame(&mut self) -> Result<RgbaImage, WindowError> {
        let t0 = Instant::now();
        let layout = solve_layout(&self.current_spec)?;
        let opts = self.render_options();
        let img = plotato_render_wgpu::render_rgba_with_layout_and_options(
            &self.current_spec,
            &layout,
            &opts,
        )?;
        self.layout = layout;
        self.last_render_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(img)
    }

    /// Apply a drag delta to a locked `axes_id` without running `solve_layout` (O(1) per mouse event).
    pub fn drag_locked(
        &mut self,
        axes_id: usize,
        pb: plotato_layout::Rect,
        dx_pt: f64,
        dy_pt: f64,
    ) -> bool {
        if !dx_pt.is_finite() || !dy_pt.is_finite() || (dx_pt.abs() < 1e-9 && dy_pt.abs() < 1e-9) {
            return false;
        }
        let fallback_bounds = self
            .layout
            .axes
            .iter()
            .find(|a| a.axes_id == axes_id)
            .map(|a| (a.x_bounds, a.y_bounds));
        let Some((fallback_x, fallback_y)) = fallback_bounds else {
            return false;
        };
        let Some(ax) = self.current_spec.axes_mut(axes_id) else {
            return false;
        };
        match &mut ax.projection {
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                let mut azim = cam.azim_deg - dx_pt * 0.6;
                while azim > 180.0 {
                    azim -= 360.0;
                }
                while azim <= -180.0 {
                    azim += 360.0;
                }
                cam.azim_deg = azim;
                cam.elev_deg = (cam.elev_deg + dy_pt * 0.6).clamp(-89.0, 89.0);
                true
            }
            AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                if pb.width <= 0.0 || pb.height <= 0.0 {
                    return false;
                }
                let x_bounds = ax.config.xlim.unwrap_or(fallback_x);
                let y_bounds = ax.config.ylim.unwrap_or(fallback_y);
                let mut dtx = -dx_pt / pb.width;
                let mut dty = dy_pt / pb.height;
                if ax.config.invert_x {
                    dtx = -dtx;
                }
                if ax.config.invert_y {
                    dty = -dty;
                }
                let new_x = pan_bounds_scaled(x_bounds, dtx, &ax.config.xscale);
                let new_y = pan_bounds_scaled(y_bounds, dty, &ax.config.yscale);
                if let (Some(xlim), Some(ylim)) = (new_x, new_y) {
                    ax.config.xlim = Some(xlim);
                    ax.config.ylim = Some(ylim);
                    true
                } else {
                    false
                }
            }
            AxesProjection::Polar | AxesProjection::Geo { .. } | AxesProjection::Taylor { .. } => {
                false
            }
        }
    }

    /// Return the `axes_id` whose `plot_box` contains canvas point `(x_pt, y_pt)`.
    pub fn hit_test_axes(&self, x_pt: f64, y_pt: f64) -> Option<usize> {
        if !x_pt.is_finite() || !y_pt.is_finite() {
            return None;
        }
        self.layout.axes.iter().find_map(|al| {
            let pb = al.plot_box;
            if pb.width > 0.0
                && pb.height > 0.0
                && x_pt >= pb.x
                && x_pt <= pb.right()
                && y_pt >= pb.y
                && y_pt <= pb.bottom()
            {
                Some(al.axes_id)
            } else {
                None
            }
        })
    }

    /// Update `cursor_readout` and `hovered_point` for canvas point `(x_pt, y_pt)`.
    pub fn update_cursor(&mut self, x_pt: f64, y_pt: f64) {
        let Some(axes_id) = self.hit_test_axes(x_pt, y_pt) else {
            self.cursor_readout = None;
            self.hovered_point = None;
            return;
        };
        let Some(al) = self.layout.axes.iter().find(|a| a.axes_id == axes_id) else {
            self.cursor_readout = None;
            self.hovered_point = None;
            return;
        };
        let Some(ax) = self.current_spec.axes_ref(axes_id) else {
            self.cursor_readout = None;
            self.hovered_point = None;
            return;
        };

        let mut next_hovered: Option<HoveredPoint> = None;
        self.cursor_readout = match &ax.projection {
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                Some(format!(
                    "elev={:.1}°, azim={:.1}°, dist={:.2}",
                    cam.elev_deg, cam.azim_deg, cam.distance
                ))
            }
            AxesProjection::Cartesian2D => canvas_to_data_2d(al, ax, x_pt, y_pt).map(|(x, y)| {
                let x_bounds = ax.config.xlim.unwrap_or(al.x_bounds);
                let y_bounds = ax.config.ylim.unwrap_or(al.y_bounds);
                let x_span = (x_bounds.1 - x_bounds.0).abs();
                let y_span = (y_bounds.1 - y_bounds.0).abs();
                next_hovered = self.nearest_data_point(axes_id, x, y, x_span, y_span);
                format!("x={}, y={}", format_coord(x), format_coord(y))
            }),
            AxesProjection::Wcs(wcs) => canvas_to_data_2d(al, ax, x_pt, y_pt).map(|(px, py)| {
                if let Some((ra, dec)) = wcs.pixel_to_world(px, py) {
                    if wcs.is_equatorial() {
                        format!(
                            "RA={}, Dec={}  (px={:.1}, {:.1})",
                            plotato_core::format_ra_sexagesimal(ra, 1.0 / 240.0),
                            plotato_core::format_dec_sexagesimal(dec, 1.0 / 3600.0),
                            px,
                            py
                        )
                    } else {
                        format!("lon={ra:.3}°, lat={dec:+.3}°  (px={px:.1}, {py:.1})")
                    }
                } else {
                    format!("px={px:.1}, py={py:.1}")
                }
            }),
            AxesProjection::Polar => {
                let pb = al.plot_box;
                let dx = x_pt - pb.center_x();
                let dy = pb.center_y() - y_pt;
                let radius = (0.5 * pb.width.min(pb.height) * 0.80).max(1.0);
                let r_frac = (dx.hypot(dy) / radius).clamp(0.0, 2.0);
                let (r_min, r_max) = ax.config.ylim.unwrap_or(al.y_bounds);
                let r = r_min + r_frac * (r_max - r_min);
                let theta0_rad = ax.config.polar.theta0_deg.to_radians();
                let theta_dir = if ax.config.polar.theta_dir < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                let theta_deg = ((dy.atan2(dx) - theta0_rad) * theta_dir)
                    .to_degrees()
                    .rem_euclid(360.0);
                Some(format!("r={}, θ={:.1}°", format_coord(r), theta_deg))
            }
            AxesProjection::Geo {
                projection,
                center_lon,
                lonlim,
                latlim,
                boundinglat,
                ..
            } => {
                let pb = al.plot_box;
                if pb.width <= 0.0 || pb.height <= 0.0 {
                    None
                } else {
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
                    let mx = x_bounds.0 + tx * (x_bounds.1 - x_bounds.0);
                    let my = y_bounds.0 + ty * (y_bounds.1 - y_bounds.0);
                    let proj_name = projection.canonical_name();
                    if let Some((lon, lat)) = inverse_project_geo(
                        mx,
                        my,
                        *projection,
                        *center_lon,
                        *lonlim,
                        *latlim,
                        *boundinglat,
                    ) {
                        Some(format!("lon={lon:.2}°, lat={lat:+.2}° ({proj_name})"))
                    } else {
                        Some(format!(
                            "x={}, y={} ({proj_name})",
                            format_coord(mx),
                            format_coord(my)
                        ))
                    }
                }
            }
            AxesProjection::Taylor {
                quadrant, std_max, ..
            } => {
                let (cx, cy, outer_r) =
                    plotato_render_wgpu::taylor_circle_geometry(al.plot_box, *quadrant);
                let smax = std_max
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or_else(|| al.y_bounds.1.abs().max(1e-12));
                if outer_r > 0.0 {
                    let dx = x_pt - cx;
                    let dy = cy - y_pt;
                    let dist = dx.hypot(dy);
                    let r_data = (dist / outer_r) * smax;
                    let corr = if dist > 1e-12 {
                        let c = (dx / dist).clamp(-1.0, 1.0);
                        if *quadrant == 1 { c.max(0.0) } else { c }
                    } else {
                        1.0
                    };
                    Some(format!(
                        "r (std)={}, corr={:.3}",
                        format_coord(r_data),
                        corr
                    ))
                } else {
                    None
                }
            }
        };
        self.hovered_point = next_hovered;
    }

    /// Zoom the subplot under `(x_pt, y_pt)` by `factor` without running `solve_layout`
    /// (O(1) per scroll event).
    pub fn zoom_at_fast(&mut self, x_pt: f64, y_pt: f64, factor: f64) -> bool {
        if !factor.is_finite() || factor <= 0.0 || (factor - 1.0).abs() < 1e-9 {
            return false;
        }
        let factor = factor.clamp(0.1, 10.0);
        let Some(axes_id) = self.hit_test_axes(x_pt, y_pt) else {
            return false;
        };
        let Some((pb, fallback_x, fallback_y)) = self
            .layout
            .axes
            .iter()
            .find(|a| a.axes_id == axes_id)
            .map(|a| (a.plot_box, a.x_bounds, a.y_bounds))
        else {
            return false;
        };
        let Some(ax) = self.current_spec.axes_mut(axes_id) else {
            return false;
        };
        match &mut ax.projection {
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                let prev = cam.distance;
                cam.distance = (cam.distance * factor).clamp(0.8, 25.0);
                (cam.distance - prev).abs() > 1e-9
            }
            AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                if pb.width <= 0.0 || pb.height <= 0.0 {
                    return false;
                }
                let x_bounds = ax.config.xlim.unwrap_or(fallback_x);
                let y_bounds = ax.config.ylim.unwrap_or(fallback_y);
                let mut tx = ((x_pt - pb.x) / pb.width).clamp(0.0, 1.0);
                let mut ty = (1.0 - (y_pt - pb.y) / pb.height).clamp(0.0, 1.0);
                if ax.config.invert_x {
                    tx = 1.0 - tx;
                }
                if ax.config.invert_y {
                    ty = 1.0 - ty;
                }
                let new_x = zoom_bounds_scaled(x_bounds, tx, factor, &ax.config.xscale);
                let new_y = zoom_bounds_scaled(y_bounds, ty, factor, &ax.config.yscale);
                if let (Some(xlim), Some(ylim)) = (new_x, new_y) {
                    ax.config.xlim = Some(xlim);
                    ax.config.ylim = Some(ylim);
                    true
                } else {
                    false
                }
            }
            AxesProjection::Polar => {
                let y_bounds = ax.config.ylim.unwrap_or(fallback_y);
                let r_max = (y_bounds.1 * factor).clamp(1e-6, 1e12);
                ax.config.ylim = Some((y_bounds.0.min(0.0), r_max));
                true
            }
            AxesProjection::Geo { .. } | AxesProjection::Taylor { .. } => false,
        }
    }

    /// Zoom the subplot under `(x_pt, y_pt)` by `factor` (`< 1.0` zooms in, `> 1.0` zooms out).
    ///
    /// On 2D axes, zooms `xlim`/`ylim` smoothly around the cursor position in scale space.
    /// On 3D / Globe3D axes, adjusts `Camera3D::distance`.
    pub fn zoom_at(&mut self, x_pt: f64, y_pt: f64, factor: f64) -> bool {
        if !factor.is_finite() || factor <= 0.0 || (factor - 1.0).abs() < 1e-9 {
            return false;
        }
        let factor = factor.clamp(0.1, 10.0);
        let Some(axes_id) = self.hit_test_axes(x_pt, y_pt) else {
            return false;
        };
        let Some((pb, fallback_x, fallback_y)) = self
            .layout
            .axes
            .iter()
            .find(|a| a.axes_id == axes_id)
            .map(|a| (a.plot_box, a.x_bounds, a.y_bounds))
        else {
            return false;
        };

        let before = self.capture_view_snapshot();
        let changed = {
            let Some(ax) = self.current_spec.axes_mut(axes_id) else {
                return false;
            };
            match &mut ax.projection {
                AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                    let prev = cam.distance;
                    cam.distance = (cam.distance * factor).clamp(0.8, 25.0);
                    (cam.distance - prev).abs() > 1e-9
                }
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                    if pb.width <= 0.0 || pb.height <= 0.0 {
                        return false;
                    }
                    let x_bounds = ax.config.xlim.unwrap_or(fallback_x);
                    let y_bounds = ax.config.ylim.unwrap_or(fallback_y);
                    let mut tx = ((x_pt - pb.x) / pb.width).clamp(0.0, 1.0);
                    let mut ty = (1.0 - (y_pt - pb.y) / pb.height).clamp(0.0, 1.0);
                    if ax.config.invert_x {
                        tx = 1.0 - tx;
                    }
                    if ax.config.invert_y {
                        ty = 1.0 - ty;
                    }

                    let new_x = zoom_bounds_scaled(x_bounds, tx, factor, &ax.config.xscale);
                    let new_y = zoom_bounds_scaled(y_bounds, ty, factor, &ax.config.yscale);
                    if let (Some(xlim), Some(ylim)) = (new_x, new_y) {
                        ax.config.xlim = Some(xlim);
                        ax.config.ylim = Some(ylim);
                        true
                    } else {
                        false
                    }
                }
                AxesProjection::Polar => {
                    let y_bounds = ax.config.ylim.unwrap_or(fallback_y);
                    let r_max = (y_bounds.1 * factor).clamp(1e-6, 1e12);
                    ax.config.ylim = Some((y_bounds.0.min(0.0), r_max));
                    true
                }
                AxesProjection::Geo { .. } | AxesProjection::Taylor { .. } => false,
            }
        };

        if changed {
            self.push_snapshot_internal(before);
            if let Ok(layout) = solve_layout(&self.current_spec) {
                self.layout = layout;
            }
            self.update_cursor(x_pt, y_pt);
        }
        changed
    }

    /// Drag interaction starting at `(start_x_pt, start_y_pt)` with delta `(dx_pt, dy_pt)`.
    ///
    /// On 2D axes, pans `xlim`/`ylim`.
    /// On 3D and Globe3D axes, orbits `Camera3D` (`azim_deg`, `elev_deg`).
    pub fn drag(&mut self, start_x_pt: f64, start_y_pt: f64, dx_pt: f64, dy_pt: f64) -> bool {
        if !dx_pt.is_finite() || !dy_pt.is_finite() || (dx_pt.abs() < 1e-9 && dy_pt.abs() < 1e-9) {
            return false;
        }
        let Some(axes_id) = self.hit_test_axes(start_x_pt, start_y_pt) else {
            return false;
        };
        let Some((pb, fallback_x, fallback_y)) = self
            .layout
            .axes
            .iter()
            .find(|a| a.axes_id == axes_id)
            .map(|a| (a.plot_box, a.x_bounds, a.y_bounds))
        else {
            return false;
        };

        let before = self.capture_view_snapshot();
        let changed = {
            let Some(ax) = self.current_spec.axes_mut(axes_id) else {
                return false;
            };
            match &mut ax.projection {
                AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                    let mut azim = cam.azim_deg - dx_pt * 0.6;
                    while azim > 180.0 {
                        azim -= 360.0;
                    }
                    while azim <= -180.0 {
                        azim += 360.0;
                    }
                    cam.azim_deg = azim;
                    cam.elev_deg = (cam.elev_deg + dy_pt * 0.6).clamp(-89.0, 89.0);
                    true
                }
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                    if pb.width <= 0.0 || pb.height <= 0.0 {
                        return false;
                    }
                    let x_bounds = ax.config.xlim.unwrap_or(fallback_x);
                    let y_bounds = ax.config.ylim.unwrap_or(fallback_y);
                    let mut dtx = -dx_pt / pb.width;
                    let mut dty = dy_pt / pb.height;
                    if ax.config.invert_x {
                        dtx = -dtx;
                    }
                    if ax.config.invert_y {
                        dty = -dty;
                    }

                    let new_x = pan_bounds_scaled(x_bounds, dtx, &ax.config.xscale);
                    let new_y = pan_bounds_scaled(y_bounds, dty, &ax.config.yscale);
                    if let (Some(xlim), Some(ylim)) = (new_x, new_y) {
                        ax.config.xlim = Some(xlim);
                        ax.config.ylim = Some(ylim);
                        true
                    } else {
                        false
                    }
                }
                AxesProjection::Polar
                | AxesProjection::Geo { .. }
                | AxesProjection::Taylor { .. } => false,
            }
        };

        if changed {
            self.push_snapshot_internal(before);
            if let Ok(layout) = solve_layout(&self.current_spec) {
                self.layout = layout;
            }
            self.update_cursor(start_x_pt + dx_pt, start_y_pt + dy_pt);
        }
        changed
    }

    /// Replace the active figure specification with a newly received `new_spec` (e.g. from
    /// live `--watch` hot-reload).
    ///
    /// Solves layout first so `self` remains unchanged on error, updates both `original_spec`
    /// and `current_spec`, clears stale hover state and view navigation history, and sets a
    /// subtle `"Live updated"` status message.
    pub fn replace_spec(&mut self, new_spec: FigureSpec) -> Result<(), WindowError> {
        let layout = solve_layout(&new_spec)?;
        self.replace_spec_with_layout(new_spec, layout);
        Ok(())
    }

    pub(crate) fn replace_spec_with_layout(&mut self, new_spec: FigureSpec, layout: LayoutResult) {
        self.original_spec = new_spec.clone();
        self.current_spec = new_spec;
        self.layout = layout;
        self.cursor_readout = None;
        self.hovered_point = None;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.status_message = Some("Live updated".to_string());
    }

    /// Restore `current_spec` back to `original_spec`.
    ///
    /// Pushes the current view onto the undo stack first (when it differs from the original view)
    /// so an accidental reset can be undone with [`Self::undo_view`].
    pub fn reset_view(&mut self) {
        let before = self.capture_view_snapshot();
        let original_snap = capture_spec_snapshot(&self.original_spec);
        if before != original_snap {
            self.push_snapshot_internal(before);
        }
        self.current_spec = self.original_spec.clone();
        if let Ok(layout) = solve_layout(&self.current_spec) {
            self.layout = layout;
        }
        self.hovered_point = None;
        self.status_message = Some("View reset".to_string());
    }

    /// Toggle between `wgpu-fast` (1x analytical SDF AA) and `wgpu-quality` (4x MSAA).
    pub fn toggle_quality(&mut self) {
        self.fast_mode = !self.fast_mode;
        self.status_message = Some(format!("Mode: {}", self.backend_label()));
    }

    /// Toggle `grid_x`/`grid_y` on all 2D, WCS, and Polar axes in `self.current_spec`
    /// and re-solve the layout.
    pub fn toggle_grid(&mut self) {
        let next = !self.is_grid_enabled();
        let mut changed = false;
        for ax in &mut self.current_spec.axes {
            match ax.projection {
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_) | AxesProjection::Polar => {
                    ax.config.grid_x = Some(next);
                    ax.config.grid_y = Some(next);
                    changed = true;
                }
                AxesProjection::ThreeD(_)
                | AxesProjection::Geo { .. }
                | AxesProjection::Globe3D { .. }
                | AxesProjection::Taylor { .. } => {}
            }
        }
        if changed && let Ok(layout) = solve_layout(&self.current_spec) {
            self.layout = layout;
        }
        self.status_message = Some(if next { "Grid: ON" } else { "Grid: OFF" }.to_string());
    }

    /// Export the current (zoomed/panned) figure view in `format` into `dir`, picking a
    /// non-clobbering filename (`plotato_export.<ext>`, `plotato_export_1.<ext>`, ...).
    ///
    /// Records a human-readable confirmation or error toast in `status_message`.
    pub fn export_current_view(
        &mut self,
        format: ExportFormat,
        dir: &Path,
    ) -> Result<PathBuf, String> {
        let path = next_available_export_path(dir, "plotato_export", format.extension());
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("plotato_export")
            .to_string();
        match self.export_to_path_bytes(&path) {
            Ok(bytes) => {
                self.status_message =
                    Some(format!("Saved {file_name} ({})", format_file_size(bytes)));
                Ok(path)
            }
            Err(err) => {
                let msg = err.to_string();
                self.status_message = Some(format!("Export error: {msg}"));
                Err(msg)
            }
        }
    }

    fn default_export_dir(&self) -> PathBuf {
        self.export_dir
            .clone()
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
    }

    /// Export the current figure to a non-clobbering `.png` file in `export_dir` (or CWD),
    /// recording a human-readable confirmation in `status_message`.
    pub fn export_default_png(&mut self) -> Result<PathBuf, String> {
        let dir = self.default_export_dir();
        self.export_current_view(ExportFormat::Png, &dir)
    }

    /// Export the current figure to a non-clobbering `.svg` file in `export_dir` (or CWD),
    /// recording a human-readable confirmation in `status_message`.
    pub fn export_default_svg(&mut self) -> Result<PathBuf, String> {
        let dir = self.default_export_dir();
        self.export_current_view(ExportFormat::Svg, &dir)
    }

    /// Export the current figure to a non-clobbering `.pdf` file in `export_dir` (or CWD),
    /// recording a human-readable confirmation in `status_message`.
    pub fn export_default_pdf(&mut self) -> Result<PathBuf, String> {
        let dir = self.default_export_dir();
        self.export_current_view(ExportFormat::Pdf, &dir)
    }

    /// Export the current figure to `.svg`, `.pdf`, `.typ`, `.html`, `.png`, or `.json`.
    pub fn export_to_path(&self, path: &Path) -> Result<String, WindowError> {
        let bytes_written = self.export_to_path_bytes(path)?;
        Ok(format!(
            "Saved {} ({:.1} KB)",
            path.display(),
            bytes_written as f64 / 1024.0
        ))
    }

    fn export_to_path_bytes(&self, path: &Path) -> Result<usize, WindowError> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();

        let bytes_written = match ext.as_str() {
            "svg" => {
                let svg = plotato_export_svg::render_svg(&self.current_spec)
                    .map_err(|e| WindowError::Window(format!("svg export failed: {e}")))?;
                std::fs::write(path, svg.as_bytes())?;
                svg.len()
            }
            "pdf" => {
                let pdf = plotato_export_pdf::render_pdf(&self.current_spec)
                    .map_err(|e| WindowError::Window(format!("pdf export failed: {e}")))?;
                std::fs::write(path, &pdf)?;
                pdf.len()
            }
            "typ" => {
                let typ = plotato_export_typst::render_typst(&self.current_spec)
                    .map_err(|e| WindowError::Window(format!("typst export failed: {e}")))?;
                std::fs::write(path, typ.as_bytes())?;
                typ.len()
            }
            "html" => {
                let html = plotato_wasm::render_interactive_html(&self.current_spec)
                    .map_err(|e| WindowError::Window(format!("html export failed: {e}")))?;
                std::fs::write(path, html.as_bytes())?;
                html.len()
            }
            "png" => {
                let png = plotato_render_wgpu::render_png_with_options(
                    &self.current_spec,
                    &RenderOptions::quality(self.dpi),
                )?;
                std::fs::write(path, &png)?;
                png.len()
            }
            "json" => {
                let json = serde_json::to_string_pretty(&self.current_spec)
                    .map_err(|e| WindowError::Window(format!("json export failed: {e}")))?;
                std::fs::write(path, json.as_bytes())?;
                json.len()
            }
            other => {
                return Err(WindowError::Window(format!(
                    "unsupported export format '.{other}' (expected svg, pdf, typ, html, png, json)"
                )));
            }
        };

        Ok(bytes_written)
    }
}

fn capture_spec_snapshot(spec: &FigureSpec) -> ViewSnapshot {
    let axes = spec
        .axes
        .iter()
        .map(|ax| {
            let camera = match &ax.projection {
                AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                    Some(cam.clone())
                }
                _ => None,
            };
            AxesViewSnapshot {
                axes_id: ax.id,
                xlim: ax.config.xlim,
                ylim: ax.config.ylim,
                camera,
            }
        })
        .collect();
    ViewSnapshot { axes }
}

/// Pick the next non-colliding export filename in `dir`:
/// `<stem>.<ext>`, then `<stem>_1.<ext>`, `<stem>_2.<ext>`, ...
pub fn next_available_export_path(dir: &Path, stem: &str, ext: &str) -> PathBuf {
    let first = dir.join(format!("{stem}.{ext}"));
    if !first.exists() {
        return first;
    }
    let mut index = 1usize;
    loop {
        let candidate = dir.join(format!("{stem}_{index}.{ext}"));
        if !candidate.exists() {
            return candidate;
        }
        index += 1;
    }
}

fn canvas_to_data_2d(al: &AxesLayout, ax: &AxesSpec, x_pt: f64, y_pt: f64) -> Option<(f64, f64)> {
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

fn transformed_domain_bounds(scale: &ScaleKind) -> Option<(Option<f64>, Option<f64>)> {
    match scale {
        ScaleKind::Logit => Some((
            Some(scale_forward(1e-6, scale)),
            Some(scale_forward(1.0 - 1e-6, scale)),
        )),
        ScaleKind::SineLat => Some((
            Some(scale_forward(-90.0, scale)),
            Some(scale_forward(90.0, scale)),
        )),
        ScaleKind::MercatorLat { thresh } => {
            let bound = if thresh.is_finite() {
                thresh.abs().clamp(1.0, 89.999)
            } else {
                85.0
            };
            Some((
                Some(scale_forward(-bound, scale)),
                Some(scale_forward(bound, scale)),
            ))
        }
        ScaleKind::Inverse => Some((None, Some(-1e-12))),
        ScaleKind::Exp { inverse: false, .. } => Some((Some(1e-12), None)),
        ScaleKind::Linear
        | ScaleKind::Log { .. }
        | ScaleKind::Symlog { .. }
        | ScaleKind::Categorical(_)
        | ScaleKind::DateTime
        | ScaleKind::Power { .. }
        | ScaleKind::Exp { inverse: true, .. }
        | ScaleKind::Cutoff { .. }
        | ScaleKind::Asinh { .. } => None,
    }
}

fn finalize_scaled_bounds(v0: f64, v1: f64, scale: &ScaleKind) -> Option<(f64, f64)> {
    if !v0.is_finite() || !v1.is_finite() {
        return None;
    }
    let (v0, v1) = match scale {
        ScaleKind::Logit => (v0.clamp(1e-6, 1.0 - 1e-6), v1.clamp(1e-6, 1.0 - 1e-6)),
        ScaleKind::SineLat => (v0.clamp(-90.0, 90.0), v1.clamp(-90.0, 90.0)),
        ScaleKind::MercatorLat { thresh } => {
            let bound = if thresh.is_finite() {
                thresh.abs().clamp(1.0, 89.999)
            } else {
                85.0
            };
            (v0.clamp(-bound, bound), v1.clamp(-bound, bound))
        }
        ScaleKind::Log { .. } | ScaleKind::Inverse | ScaleKind::Exp { inverse: true, .. } => {
            if v0 <= 0.0 || v1 <= 0.0 {
                return None;
            }
            (v0, v1)
        }
        ScaleKind::Linear
        | ScaleKind::Symlog { .. }
        | ScaleKind::Categorical(_)
        | ScaleKind::DateTime
        | ScaleKind::Power { .. }
        | ScaleKind::Exp { inverse: false, .. }
        | ScaleKind::Cutoff { .. }
        | ScaleKind::Asinh { .. } => (v0, v1),
    };
    if !v0.is_finite() || !v1.is_finite() || v1 <= v0 {
        None
    } else {
        Some((v0, v1))
    }
}

fn zoom_bounds_scaled(
    bounds: (f64, f64),
    anchor_t: f64,
    factor: f64,
    scale: &ScaleKind,
) -> Option<(f64, f64)> {
    let f0 = scale_forward(bounds.0, scale);
    let f1 = scale_forward(bounds.1, scale);
    if !f0.is_finite() || !f1.is_finite() || (f1 - f0).abs() < 1e-30 {
        return None;
    }
    let fc = f0 + anchor_t * (f1 - f0);
    let mut nf0 = fc - (fc - f0) * factor;
    let mut nf1 = fc + (f1 - fc) * factor;
    if let Some((fmin, fmax)) = transformed_domain_bounds(scale) {
        if let Some(lo) = fmin {
            nf0 = nf0.max(lo);
        }
        if let Some(hi) = fmax {
            let eff_hi = if matches!(scale, ScaleKind::Inverse) {
                (f1 * 0.05).min(hi)
            } else {
                hi
            };
            nf1 = nf1.min(eff_hi);
        }
    }
    let v0 = scale_inverse(nf0, scale);
    let v1 = scale_inverse(nf1, scale);
    finalize_scaled_bounds(v0, v1, scale)
}

fn pan_bounds_scaled(bounds: (f64, f64), delta_t: f64, scale: &ScaleKind) -> Option<(f64, f64)> {
    let f0 = scale_forward(bounds.0, scale);
    let f1 = scale_forward(bounds.1, scale);
    if !f0.is_finite() || !f1.is_finite() || (f1 - f0).abs() < 1e-30 {
        return None;
    }
    let mut shift = delta_t * (f1 - f0);
    if let Some((fmin, fmax)) = transformed_domain_bounds(scale) {
        let lo_shift = fmin
            .map(|lo| (lo - f0).min(0.0))
            .unwrap_or(f64::NEG_INFINITY);
        let hi_shift = fmax
            .map(|hi| {
                let eff_hi = if matches!(scale, ScaleKind::Inverse) {
                    (f1 * 0.05).min(hi)
                } else {
                    hi
                };
                (eff_hi - f1).max(0.0)
            })
            .unwrap_or(f64::INFINITY);
        shift = shift.clamp(lo_shift, hi_shift);
    }
    let v0 = scale_inverse(f0 + shift, scale);
    let v1 = scale_inverse(f1 + shift, scale);
    finalize_scaled_bounds(v0, v1, scale)
}

fn format_coord(v: f64) -> String {
    let v = if v.abs() < 1e-12 { 0.0 } else { v };
    let abs = v.abs();
    if abs != 0.0 && !(1e-3..1e5).contains(&abs) {
        format!("{v:.3e}")
    } else if abs >= 100.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.4}")
    }
}

fn format_file_size(bytes: usize) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 10 * 1024 {
        format!("{:.0} KB", bytes as f64 / 1024.0)
    } else if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

fn wrap_lon_180(lon_deg: f64) -> f64 {
    let mut lon = (lon_deg + 180.0).rem_euclid(360.0) - 180.0;
    if lon == -180.0 && lon_deg > 0.0 {
        lon = 180.0;
    }
    lon
}

/// Invert projected map coordinates `(mx, my)` back to `(lon_deg, lat_deg)` for any [`GeoProjection`].
///
/// Uses exact analytical inverses for standard cylindrical, azimuthal, pseudocylindrical, and polar
/// projections, and a fast damped 2D Newton-Raphson solver backed by `project_lonlat_shifted` for
/// the remaining projections. Returns `None` if `(mx, my)` lies outside the projection's valid domain.
pub fn inverse_project_geo(
    mx: f64,
    my: f64,
    proj: GeoProjection,
    center_lon: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
) -> Option<(f64, f64)> {
    if !mx.is_finite() || !my.is_finite() || !center_lon.is_finite() {
        return None;
    }

    match proj {
        GeoProjection::PlateCarree => {
            if mx.abs() <= 180.0 + 1e-6 && my.abs() <= 90.0 + 1e-6 {
                Some((wrap_lon_180(mx + center_lon), my.clamp(-90.0, 90.0)))
            } else {
                None
            }
        }
        GeoProjection::Mercator => {
            if mx.abs() > PI + 1e-6 {
                return None;
            }
            let lat = (2.0 * my.exp().atan() - FRAC_PI_2).to_degrees();
            if lat.abs() <= 85.0 + 1e-4 {
                Some((
                    wrap_lon_180(mx.to_degrees() + center_lon),
                    lat.clamp(-85.0, 85.0),
                ))
            } else {
                None
            }
        }
        GeoProjection::Orthographic {
            center_lon: clon,
            center_lat: clat,
        } => {
            let rho = mx.hypot(my);
            if rho > 1.0 + 1e-6 {
                return None;
            }
            let clat_c = clat.clamp(-90.0, 90.0);
            if rho < 1e-12 {
                return Some((wrap_lon_180(clon), clat_c));
            }
            let c = rho.min(1.0).asin();
            let (sc, cc) = c.sin_cos();
            let (s0, c0) = clat_c.to_radians().sin_cos();
            let lat = (cc * s0 + (my * sc * c0) / rho)
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees();
            let dlon = (mx * sc).atan2(rho * c0 * cc - my * s0 * sc).to_degrees();
            Some((wrap_lon_180(clon + dlon), lat))
        }
        GeoProjection::Mollweide => {
            if my.abs() > SQRT_2 + 1e-6 {
                return None;
            }
            let theta = (my / SQRT_2).clamp(-1.0, 1.0).asin();
            let cos_theta = theta.cos();
            let lat = ((2.0 * theta + (2.0 * theta).sin()) / PI)
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees();
            let lon_rad = if cos_theta.abs() < 1e-10 {
                if mx.abs() > 1e-4 {
                    return None;
                }
                0.0
            } else {
                mx * PI / (2.0 * SQRT_2 * cos_theta)
            };
            if lon_rad.abs() <= PI + 1e-6 {
                Some((wrap_lon_180(lon_rad.to_degrees() + center_lon), lat))
            } else {
                None
            }
        }
        GeoProjection::Sinusoidal => {
            if my.abs() > FRAC_PI_2 + 1e-6 {
                return None;
            }
            let lat_rad = my.clamp(-FRAC_PI_2, FRAC_PI_2);
            let cos_lat = lat_rad.cos();
            let lon_rad = if cos_lat.abs() < 1e-10 {
                if mx.abs() > 1e-4 {
                    return None;
                }
                0.0
            } else {
                mx / cos_lat
            };
            if lon_rad.abs() <= PI + 1e-6 {
                Some((
                    wrap_lon_180(lon_rad.to_degrees() + center_lon),
                    lat_rad.to_degrees(),
                ))
            } else {
                None
            }
        }
        GeoProjection::Miller { center_lon: clon } => {
            if mx.abs() > PI + 1e-6 {
                return None;
            }
            let lat = (2.5 * ((0.8 * my).exp().atan() - FRAC_PI_4)).to_degrees();
            if lat.abs() <= 90.0 + 1e-4 {
                Some((wrap_lon_180(mx.to_degrees() + clon), lat.clamp(-90.0, 90.0)))
            } else {
                None
            }
        }
        GeoProjection::NorthPolarStereo { center_lon: clon } => {
            let r = mx.hypot(my);
            let lat = 90.0 - 2.0 * r.atan().to_degrees();
            if lat >= -1e-6 {
                let dlon = if r < 1e-12 {
                    0.0
                } else {
                    mx.atan2(-my).to_degrees()
                };
                Some((wrap_lon_180(clon + dlon), lat.clamp(0.0, 90.0)))
            } else {
                None
            }
        }
        GeoProjection::SouthPolarStereo { center_lon: clon } => {
            let r = mx.hypot(my);
            let lat = -90.0 + 2.0 * r.atan().to_degrees();
            if lat <= 1e-6 {
                let dlon = if r < 1e-12 {
                    0.0
                } else {
                    mx.atan2(my).to_degrees()
                };
                Some((wrap_lon_180(clon + dlon), lat.clamp(-90.0, 0.0)))
            } else {
                None
            }
        }
        GeoProjection::NorthPolarAeqd { center_lon: clon } => {
            let r = mx.hypot(my);
            let lat = 90.0 - r.to_degrees();
            if lat >= -1e-6 {
                let dlon = if r < 1e-12 {
                    0.0
                } else {
                    mx.atan2(-my).to_degrees()
                };
                Some((wrap_lon_180(clon + dlon), lat.clamp(0.0, 90.0)))
            } else {
                None
            }
        }
        GeoProjection::SouthPolarAeqd { center_lon: clon } => {
            let r = mx.hypot(my);
            let lat = -90.0 + r.to_degrees();
            if lat <= 1e-6 {
                let dlon = if r < 1e-12 {
                    0.0
                } else {
                    mx.atan2(my).to_degrees()
                };
                Some((wrap_lon_180(clon + dlon), lat.clamp(-90.0, 0.0)))
            } else {
                None
            }
        }
        GeoProjection::NorthPolarLaea { center_lon: clon } => {
            let r = mx.hypot(my);
            if r > SQRT_2 + 1e-6 {
                return None;
            }
            let lat = 90.0 - 2.0 * (0.5 * r).min(1.0).asin().to_degrees();
            let dlon = if r < 1e-12 {
                0.0
            } else {
                mx.atan2(-my).to_degrees()
            };
            Some((wrap_lon_180(clon + dlon), lat.clamp(0.0, 90.0)))
        }
        GeoProjection::SouthPolarLaea { center_lon: clon } => {
            let r = mx.hypot(my);
            if r > SQRT_2 + 1e-6 {
                return None;
            }
            let lat = -90.0 + 2.0 * (0.5 * r).min(1.0).asin().to_degrees();
            let dlon = if r < 1e-12 {
                0.0
            } else {
                mx.atan2(my).to_degrees()
            };
            Some((wrap_lon_180(clon + dlon), lat.clamp(-90.0, 0.0)))
        }
        GeoProjection::NorthPolarGnomonic { center_lon: clon } => {
            let r = mx.hypot(my);
            let lat = 90.0 - r.atan().to_degrees();
            if lat >= 30.0 - 1e-6 {
                let dlon = if r < 1e-12 {
                    0.0
                } else {
                    mx.atan2(-my).to_degrees()
                };
                Some((wrap_lon_180(clon + dlon), lat.clamp(30.0, 90.0)))
            } else {
                None
            }
        }
        GeoProjection::SouthPolarGnomonic { center_lon: clon } => {
            let r = mx.hypot(my);
            let lat = -90.0 + r.atan().to_degrees();
            if lat <= -30.0 + 1e-6 {
                let dlon = if r < 1e-12 {
                    0.0
                } else {
                    mx.atan2(my).to_degrees()
                };
                Some((wrap_lon_180(clon + dlon), lat.clamp(-90.0, -30.0)))
            } else {
                None
            }
        }
        _ => inverse_project_geo_numeric(mx, my, proj, center_lon, lonlim, latlim, boundinglat),
    }
}

fn inverse_project_geo_numeric(
    mx: f64,
    my: f64,
    proj: GeoProjection,
    center_lon: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
) -> Option<(f64, f64)> {
    let eff_clon = proj.effective_center_lon(center_lon);
    let (lon0, lon1) = match lonlim {
        Some((a, b)) if a.is_finite() && b.is_finite() => (a.min(b), a.max(b)),
        _ => (eff_clon - 179.0, eff_clon + 179.0),
    };
    let (mut lat0, mut lat1) = match latlim {
        Some((a, b)) if a.is_finite() && b.is_finite() => {
            (a.min(b).clamp(-89.5, 89.5), a.max(b).clamp(-89.5, 89.5))
        }
        _ => (-89.0, 89.0),
    };
    if let Some(blat) = boundinglat
        && blat.is_finite()
    {
        if blat > 0.0 {
            lat0 = lat0.max(blat.clamp(-89.5, 89.5));
        } else {
            lat1 = lat1.min(blat.clamp(-89.5, 89.5));
        }
    }
    if lat0 > lat1 {
        std::mem::swap(&mut lat0, &mut lat1);
    }

    // Coarse grid seed search
    let mut best_lon = 0.5 * (lon0 + lon1);
    let mut best_lat = 0.5 * (lat0 + lat1);
    let mut best_err2 = f64::INFINITY;
    let n_lon = 13;
    let n_lat = 9;
    for i in 0..n_lon {
        let u = i as f64 / (n_lon - 1) as f64;
        let lon = lon0 + u * (lon1 - lon0);
        for j in 0..n_lat {
            let v = j as f64 / (n_lat - 1) as f64;
            let lat = lat0 + v * (lat1 - lat0);
            if let Some([fx, fy]) = project_lonlat_shifted(lon, lat, proj, center_lon) {
                let err2 = (fx - mx).powi(2) + (fy - my).powi(2);
                if err2 < best_err2 {
                    best_err2 = err2;
                    best_lon = lon;
                    best_lat = lat;
                }
            }
        }
    }
    if !best_err2.is_finite() {
        return None;
    }

    // Damped 2D Newton-Raphson refinement
    let (bx0, bx1, by0, by1) = projection_bounds(proj);
    let scale = (bx1 - bx0).abs().max((by1 - by0).abs()).max(1e-6);
    let tol = 1e-3 * scale;
    let mut lon = best_lon;
    let mut lat = best_lat;
    let h = 1e-3;

    for _ in 0..14 {
        let Some([fx, fy]) = project_lonlat_shifted(lon, lat, proj, center_lon) else {
            break;
        };
        let rx = fx - mx;
        let ry = fy - my;
        let err = rx.hypot(ry);
        if err <= 1e-7 * scale {
            return Some((wrap_lon_180(lon), lat.clamp(-90.0, 90.0)));
        }

        let Some([fx_dlon, fy_dlon]) = project_lonlat_shifted(lon + h, lat, proj, center_lon)
        else {
            break;
        };
        let dlat_step = if lat + h <= 89.99 { h } else { -h };
        let Some([fx_dlat, fy_dlat]) =
            project_lonlat_shifted(lon, lat + dlat_step, proj, center_lon)
        else {
            break;
        };

        let j00 = (fx_dlon - fx) / h;
        let j10 = (fy_dlon - fy) / h;
        let j01 = (fx_dlat - fx) / dlat_step;
        let j11 = (fy_dlat - fy) / dlat_step;
        let det = j00 * j11 - j01 * j10;
        if !det.is_finite() || det.abs() < 1e-18 {
            break;
        }

        let step_lon = ((j11 * rx - j01 * ry) / det).clamp(-30.0, 30.0);
        let step_lat = ((-j10 * rx + j00 * ry) / det).clamp(-20.0, 20.0);

        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..5 {
            let cand_lon = lon - alpha * step_lon;
            let cand_lat = (lat - alpha * step_lat).clamp(-89.999, 89.999);
            if let Some([cx, cy]) = project_lonlat_shifted(cand_lon, cand_lat, proj, center_lon)
                && (cx - mx).hypot(cy - my) < err
            {
                lon = cand_lon;
                lat = cand_lat;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    let [fx, fy] = project_lonlat_shifted(lon, lat, proj, center_lon)?;
    if (fx - mx).hypot(fy - my) <= tol {
        Some((wrap_lon_180(lon), lat.clamp(-90.0, 90.0)))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_style::{Color, MarkerShape};

    fn make_2d_state() -> ViewerState {
        let mut fig = FigureSpec::subplots(1, 1).with_suptitle("History & Hover Test");
        fig.add_line(
            0,
            vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
            vec![1.0, 3.0, 2.0, 5.0, 4.0, 7.0],
            Some("Signal"),
        )
        .unwrap();
        let ax = fig.axes_mut(0).unwrap();
        ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
        ViewerState::new(fig).unwrap()
    }

    #[test]
    fn view_history_2d_undo_redo_and_branch_clear() {
        let mut state = make_2d_state();
        assert!(!state.can_undo());
        assert!(!state.can_redo());
        assert!(!state.undo_view());
        assert!(!state.redo_view());
        assert_eq!(state.history_cap(), DEFAULT_VIEW_HISTORY_CAP);

        let pb = state.layout.axes[0].plot_box;
        let cx = pb.center_x();
        let cy = pb.center_y();

        // Step 1: zoom in 0.5x -> [2.5, 7.5] x [2.5, 7.5]
        assert!(state.zoom_at(cx, cy, 0.5));
        assert!(state.can_undo());
        assert!(!state.can_redo());
        assert_eq!(state.undo_len(), 1);
        let z1_xlim = state.current_spec.axes[0].config.xlim.unwrap();

        // Step 2: pan right by 20% -> [1.5, 6.5]
        assert!(state.drag(cx, cy, pb.width * 0.2, 0.0));
        assert_eq!(state.undo_len(), 2);
        let p1_xlim = state.current_spec.axes[0].config.xlim.unwrap();
        assert!((p1_xlim.0 - 1.5).abs() < 1e-6 && (p1_xlim.1 - 6.5).abs() < 1e-6);

        // Undo pan -> back to zoom 1
        assert!(state.undo_view());
        assert_eq!(state.current_spec.axes[0].config.xlim, Some(z1_xlim));
        assert!(state.can_undo());
        assert!(state.can_redo());
        assert_eq!(state.undo_len(), 1);
        assert_eq!(state.redo_len(), 1);
        assert_eq!(state.status_message(), Some("View: Back"));

        // Undo zoom -> back to original [0, 10]
        assert!(state.undo_view());
        assert_eq!(state.current_spec.axes[0].config.xlim, Some((0.0, 10.0)));
        assert_eq!(state.current_spec.axes[0].config.ylim, Some((0.0, 10.0)));
        assert!(!state.can_undo());
        assert!(state.can_redo());
        assert_eq!(state.redo_len(), 2);

        // Redo zoom -> back to z1
        assert!(state.redo_view());
        assert_eq!(state.current_spec.axes[0].config.xlim, Some(z1_xlim));
        assert_eq!(state.status_message(), Some("View: Forward"));

        // New interaction clears redo branch
        assert!(state.zoom_at(cx, cy, 0.5));
        assert!(!state.can_redo());
        assert_eq!(state.redo_len(), 0);
        assert_eq!(state.undo_len(), 2);
    }

    #[test]
    fn view_history_reset_is_undoable() {
        let mut state = make_2d_state();
        let pb = state.layout.axes[0].plot_box;

        // Reset on unmodified view does not push a spurious entry
        state.reset_view();
        assert!(!state.can_undo());

        // Zoom in, then accidentally reset
        assert!(state.zoom_at(pb.center_x(), pb.center_y(), 0.5));
        let zoomed_x = state.current_spec.axes[0].config.xlim;
        let zoomed_y = state.current_spec.axes[0].config.ylim;
        assert_eq!(state.undo_len(), 1);

        state.reset_view();
        assert_eq!(state.current_spec.axes[0].config.xlim, Some((0.0, 10.0)));
        assert_eq!(state.current_spec.axes[0].config.ylim, Some((0.0, 10.0)));
        assert_eq!(state.status_message(), Some("View reset"));
        assert!(state.can_undo());
        assert_eq!(state.undo_len(), 2);

        // Undo recovers the zoomed view before accidental reset
        assert!(state.undo_view());
        assert_eq!(state.current_spec.axes[0].config.xlim, zoomed_x);
        assert_eq!(state.current_spec.axes[0].config.ylim, zoomed_y);

        // Redo re-applies the reset view
        assert!(state.redo_view());
        assert_eq!(state.current_spec.axes[0].config.xlim, Some((0.0, 10.0)));
        assert_eq!(state.current_spec.axes[0].config.ylim, Some((0.0, 10.0)));
    }

    #[test]
    fn view_history_3d_and_globe_camera_undo_redo() {
        let mut fig = FigureSpec::subplots(1, 2);
        fig.axes[0].projection = AxesProjection::ThreeD(Camera3D {
            elev_deg: 25.0,
            azim_deg: -45.0,
            distance: 2.5,
            ..Camera3D::default()
        });
        fig.axes[1].projection = AxesProjection::Globe3D {
            camera: Camera3D {
                elev_deg: 15.0,
                azim_deg: 10.0,
                distance: 3.0,
                ..Camera3D::default()
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::from_hex("#2b5b84").unwrap(),
            land_color: Color::from_hex("#7ea870").unwrap(),
            show_borders: false,
            show_rivers: false,
        };

        let mut state = ViewerState::new(fig).unwrap();
        let pb0 = state.layout.axes[0].plot_box;
        let pb1 = state.layout.axes[1].plot_box;

        assert!(state.drag(pb0.center_x(), pb0.center_y(), 20.0, 10.0));
        assert!(state.zoom_at(pb0.center_x(), pb0.center_y(), 0.8));
        assert!(state.drag(pb1.center_x(), pb1.center_y(), -10.0, 5.0));
        assert_eq!(state.undo_len(), 3);

        // Undo Globe3D drag
        assert!(state.undo_view());
        if let AxesProjection::Globe3D { camera, .. } = &state.current_spec.axes[1].projection {
            assert!((camera.azim_deg - 10.0).abs() < 1e-6);
            assert!((camera.elev_deg - 15.0).abs() < 1e-6);
        } else {
            panic!("expected Globe3D");
        }

        // Undo ThreeD distance zoom
        assert!(state.undo_view());
        if let AxesProjection::ThreeD(cam) = &state.current_spec.axes[0].projection {
            assert!((cam.distance - 2.5).abs() < 1e-6);
            assert!((cam.azim_deg - (-57.0)).abs() < 1e-6);
        } else {
            panic!("expected ThreeD");
        }

        // Undo ThreeD orbit -> back to initial camera
        assert!(state.undo_view());
        if let AxesProjection::ThreeD(cam) = &state.current_spec.axes[0].projection {
            assert!((cam.azim_deg - (-45.0)).abs() < 1e-6);
            assert!((cam.elev_deg - 25.0).abs() < 1e-6);
        } else {
            panic!("expected ThreeD");
        }

        // Redo restores orbit
        assert!(state.redo_view());
        if let AxesProjection::ThreeD(cam) = &state.current_spec.axes[0].projection {
            assert!((cam.azim_deg - (-57.0)).abs() < 1e-6);
            assert!((cam.elev_deg - 31.0).abs() < 1e-6);
        } else {
            panic!("expected ThreeD");
        }
    }

    #[test]
    fn view_history_cap_eviction_and_deduplication() {
        let mut state = make_2d_state().with_history_cap(3);
        assert_eq!(state.history_cap(), 3);

        // Duplicate consecutive push_view_snapshot calls collapse to 1
        state.push_view_snapshot();
        state.push_view_snapshot();
        assert_eq!(state.undo_len(), 1);

        // Push 5 distinct views -> only the 3 most recent remain
        for i in 1..=5 {
            state.current_spec.axes[0].config.xlim = Some((i as f64, i as f64 + 10.0));
            state.push_view_snapshot();
        }
        assert_eq!(state.undo_len(), 3);

        // Undo pops 5, then 4, then 3 (earliest entries were evicted)
        state.current_spec.axes[0].config.xlim = Some((99.0, 109.0));
        assert!(state.undo_view());
        assert_eq!(state.current_spec.axes[0].config.xlim, Some((5.0, 15.0)));
        assert!(state.undo_view());
        assert_eq!(state.current_spec.axes[0].config.xlim, Some((4.0, 14.0)));
        assert!(state.undo_view());
        assert_eq!(state.current_spec.axes[0].config.xlim, Some((3.0, 13.0)));
        assert!(!state.undo_view());

        // Reducing cap trims existing redo stack
        assert_eq!(state.redo_len(), 3);
        state.set_history_cap(1);
        assert_eq!(state.redo_len(), 1);

        // Cap of 0 disables recording
        state.set_history_cap(0);
        assert_eq!(state.undo_len(), 0);
        assert_eq!(state.redo_len(), 0);
        state.push_view_snapshot();
        assert!(!state.can_undo());
    }

    #[test]
    fn nearest_data_point_scans_all_five_series_kinds() {
        let mut fig = FigureSpec::subplots(1, 2);
        let c = Color::from_hex("#2b5b84").unwrap();

        // Subplot 0: Line, Scatter, vertical Bar (with bottom), horizontal Bar, ErrorBar, Stem
        fig.add_line(0, vec![1.0, 2.0], vec![1.0, 2.0], Some("LineA"))
            .unwrap();
        fig.axes[0].add_series(SeriesSpec::Scatter {
            x: vec![4.0],
            y: vec![4.0],
            sizes: vec![20.0],
            color: c,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 2,
        });
        fig.axes[0].add_series(SeriesSpec::Bar {
            positions: vec![6.0],
            heights: vec![3.0],
            bottoms: Some(vec![1.5]),
            width: 0.8,
            horizontal: false,
            color: c,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: Some("VertBar".to_string()),
            category_labels: None,
            hatch: Default::default(),
            zorder: 2,
        });
        fig.axes[0].add_series(SeriesSpec::Bar {
            positions: vec![8.0],
            heights: vec![2.5],
            bottoms: Some(vec![5.0]),
            width: 0.8,
            horizontal: true,
            color: c,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: Some("HorizBar".to_string()),
            category_labels: None,
            hatch: Default::default(),
            zorder: 2,
        });
        fig.axes[0].add_series(SeriesSpec::ErrorBar {
            x: vec![2.5],
            y: vec![7.5],
            xerr: None,
            yerr: Some(vec![0.4]),
            color: c,
            linewidth: 1.5,
            capsize: 3.0,
            marker: MarkerShape::Circle,
            markersize: 4.0,
            alpha: 1.0,
            label: Some("ErrSeries".to_string()),
            zorder: 2,
        });
        fig.axes[0].add_series(SeriesSpec::Stem {
            x: vec![9.0],
            y: vec![2.0],
            baseline: 0.0,
            line_color: c,
            marker_color: c,
            linewidth: 1.2,
            markersize: 5.0,
            alpha: 1.0,
            label: Some("StemSeries".to_string()),
            zorder: 2,
        });
        fig.axes[0].set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);

        // Subplot 1 has its own distinct point so cross-axes leakage is tested
        fig.add_line(1, vec![5.0], vec![5.0], Some("OtherSubplot"))
            .unwrap();
        fig.axes[1].set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);

        let state = ViewerState::new(fig).unwrap();

        // 1. Line point
        let hit = state
            .nearest_data_point(0, 2.05, 1.98, 10.0, 10.0)
            .expect("should hit LineA[1]");
        assert_eq!(hit.series_label.as_deref(), Some("LineA"));
        assert_eq!(hit.point_index, 1);
        assert_eq!((hit.x, hit.y), (2.0, 2.0));
        assert!(
            hit.format_readout()
                .starts_with("LineA[1]: (2.0000, 2.0000)")
        );

        // 2. Unlabeled Scatter point uses fallback series label
        let hit = state
            .nearest_data_point(0, 4.1, 4.0, 10.0, 10.0)
            .expect("should hit Scatter[0]");
        assert_eq!(hit.series_index, 1);
        assert_eq!(hit.series_label, None);
        assert_eq!(hit.point_index, 0);
        assert_eq!(hit.format_readout(), "series 1[0]: (4.0000, 4.0000)");

        // 3. Vertical Bar top (position=6.0, bottom+height=4.5)
        let hit = state
            .nearest_data_point(0, 6.0, 4.55, 10.0, 10.0)
            .expect("should hit VertBar[0]");
        assert_eq!(hit.series_label.as_deref(), Some("VertBar"));
        assert_eq!((hit.x, hit.y), (6.0, 4.5));

        // 4. Horizontal Bar tip (x=bottom+height=7.5, y=position=8.0)
        let hit = state
            .nearest_data_point(0, 7.55, 8.0, 10.0, 10.0)
            .expect("should hit HorizBar[0]");
        assert_eq!(hit.series_label.as_deref(), Some("HorizBar"));
        assert_eq!((hit.x, hit.y), (7.5, 8.0));

        // 5. ErrorBar point
        let hit = state
            .nearest_data_point(0, 2.5, 7.45, 10.0, 10.0)
            .expect("should hit ErrSeries[0]");
        assert_eq!(hit.series_label.as_deref(), Some("ErrSeries"));
        assert_eq!((hit.x, hit.y), (2.5, 7.5));

        // 6. Stem point
        let hit = state
            .nearest_data_point(0, 9.02, 2.02, 10.0, 10.0)
            .expect("should hit StemSeries[0]");
        assert_eq!(hit.series_label.as_deref(), Some("StemSeries"));
        assert_eq!((hit.x, hit.y), (9.0, 2.0));

        // Outside 3% tolerance returns None (point (5, 5) is on subplot 1, not subplot 0)
        assert!(state.nearest_data_point(0, 5.0, 5.0, 10.0, 10.0).is_none());
        let hit1 = state
            .nearest_data_point(1, 5.0, 5.0, 10.0, 10.0)
            .expect("subplot 1 should hit OtherSubplot[0]");
        assert_eq!(hit1.series_label.as_deref(), Some("OtherSubplot"));

        // Invalid spans or NaN coordinates return None
        assert!(state.nearest_data_point(0, 2.0, 2.0, 0.0, 10.0).is_none());
        assert!(
            state
                .nearest_data_point(0, f64::NAN, 2.0, 10.0, 10.0)
                .is_none()
        );
        assert!(state.nearest_data_point(99, 2.0, 2.0, 10.0, 10.0).is_none());
    }

    #[test]
    fn update_cursor_populates_and_clears_hovered_point() {
        let mut state = make_2d_state();
        let pb = state.layout.axes[0].plot_box;

        // Data point (4.0, 2.0) in [0, 10] x [0, 10] maps to (0.4, 0.2 from bottom)
        let px = pb.x + 0.4 * pb.width;
        let py = pb.y + (1.0 - 0.2) * pb.height;
        state.update_cursor(px, py);
        let hovered = state
            .hovered_point()
            .expect("cursor over (4, 2) should snap");
        assert_eq!(hovered.series_label.as_deref(), Some("Signal"));
        assert_eq!(hovered.point_index, 2);
        assert_eq!((hovered.x, hovered.y), (4.0, 2.0));

        // Far from any point -> hovered_point clears, cursor_readout stays populated
        let far_x = pb.x + 0.5 * pb.width;
        let far_y = pb.y + 0.1 * pb.height; // y = 9.0
        state.update_cursor(far_x, far_y);
        assert!(state.cursor_readout().is_some());
        assert!(state.hovered_point().is_none());

        // Outside plot box -> both clear
        state.update_cursor(-5.0, -5.0);
        assert!(state.cursor_readout().is_none());
        assert!(state.hovered_point().is_none());
    }

    #[test]
    fn export_current_view_uses_zoomed_spec_and_increments_filenames() {
        let mut state = make_2d_state();
        state.dpi = 96.0;
        let pb = state.layout.axes[0].plot_box;

        // Zoom in so exported SVG reflects zoomed view bounds (not original bounds)
        assert!(state.zoom_at(pb.center_x(), pb.center_y(), 0.5));
        let (x0, x1) = state.current_spec.axes[0].config.xlim.unwrap();
        assert!((x0 - 2.5).abs() < 1e-6 && (x1 - 7.5).abs() < 1e-6);

        let tmp = std::env::temp_dir().join(format!(
            "plotato_window_export_current_view_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // First SVG -> plotato_export.svg
        let svg1 = state
            .export_current_view(ExportFormat::Svg, &tmp)
            .expect("first SVG export");
        assert_eq!(svg1, tmp.join("plotato_export.svg"));
        let svg1_text = std::fs::read_to_string(&svg1).unwrap();
        assert!(svg1_text.starts_with("<svg"));
        assert!(
            state
                .status_message()
                .unwrap()
                .starts_with("Saved plotato_export.svg (")
        );

        // Second SVG in same directory -> plotato_export_1.svg (does not clobber first)
        let svg2 = state
            .export_current_view(ExportFormat::Svg, &tmp)
            .expect("second SVG export");
        assert_eq!(svg2, tmp.join("plotato_export_1.svg"));
        assert!(
            state
                .status_message()
                .unwrap()
                .starts_with("Saved plotato_export_1.svg (")
        );

        // Reset view and export SVG again -> differs from zoomed SVG
        state.reset_view();
        let svg_reset = state
            .export_current_view(ExportFormat::Svg, &tmp)
            .expect("third SVG export");
        assert_eq!(svg_reset, tmp.join("plotato_export_2.svg"));
        let svg_reset_text = std::fs::read_to_string(&svg_reset).unwrap();
        assert_ne!(
            svg1_text, svg_reset_text,
            "zoomed SVG export should differ from reset SVG export"
        );

        // PDF export
        let pdf1 = state
            .export_current_view(ExportFormat::Pdf, &tmp)
            .expect("PDF export");
        assert_eq!(pdf1, tmp.join("plotato_export.pdf"));
        assert!(std::fs::read(&pdf1).unwrap().starts_with(b"%PDF-"));
        assert!(
            state
                .status_message()
                .unwrap()
                .starts_with("Saved plotato_export.pdf (")
        );

        // PNG export
        let png1 = state
            .export_current_view(ExportFormat::Png, &tmp)
            .expect("PNG export");
        assert_eq!(png1, tmp.join("plotato_export.png"));
        assert!(
            std::fs::read(&png1)
                .unwrap()
                .starts_with(b"\x89PNG\r\n\x1a\n")
        );
        assert!(
            state
                .status_message()
                .unwrap()
                .starts_with("Saved plotato_export.png (")
        );

        // Non-existent target directory surfaces clean error toast
        let missing = tmp.join("does_not_exist_subdir");
        let err = state
            .export_current_view(ExportFormat::Svg, &missing)
            .unwrap_err();
        assert!(!err.is_empty());
        assert!(state.status_message().unwrap().starts_with("Export error:"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
